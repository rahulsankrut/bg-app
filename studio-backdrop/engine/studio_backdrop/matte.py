"""Robust Video Matting (RVM) ONNX inference and high-speed white-wall compositing."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
from PIL import Image

from .models import ensure_model, resolve_model_key

SPEED_PROFILES: dict[str, tuple[str, int]] = {
    # profile -> (backbone, target_internal_long_side_px)
    "fast": ("mobilenetv3", 384),
    "balanced": ("mobilenetv3", 512),
    "quality": ("resnet50", 512),
}


def _even(n: int) -> int:
    return max(2, (int(n) // 2) * 2)


@dataclass(frozen=True)
class MatteConfig:
    speed: str = "balanced"
    backbone_override: Optional[str] = None
    downsample_ratio_override: Optional[float] = None
    matte_max_side: int = 1920  # Run ONNX DGF at <=1080p while compositing at full native resolution (e.g. 4K)
    threads: Optional[int] = None
    white_despill: bool = True
    edge_tightness: float = 0.0  # -1.0 (softer hair) .. +1.0 (tighter cutout)
    warmup_passes: int = 3

    @property
    def backbone(self) -> str:
        if self.backbone_override:
            return self.backbone_override
        if self.speed not in SPEED_PROFILES:
            raise ValueError(
                f"Unknown speed profile '{self.speed}'. Choose from: {list(SPEED_PROFILES)}"
            )
        return SPEED_PROFILES[self.speed][0]

    def matte_dimensions_for(self, width: int, height: int) -> tuple[int, int]:
        """Compute ONNX matting resolution (capped at matte_max_side for 4K+ speed)."""
        max_side = int(self.matte_max_side or 0)
        long_side = max(width, height, 1)
        if max_side <= 0 or long_side <= max_side:
            return width, height
        scale = max_side / float(long_side)
        return _even(round(width * scale)), _even(round(height * scale))

    def downsample_ratio_for(self, matte_width: int, matte_height: int) -> float:
        if self.downsample_ratio_override is not None:
            return float(np.clip(self.downsample_ratio_override, 0.1, 1.0))
        target_long = SPEED_PROFILES.get(self.speed, ("mobilenetv3", 512))[1]
        max_dim = max(matte_width, matte_height, 1)
        ratio = min(target_long / float(max_dim), 1.0)
        return float(np.clip(ratio, 0.125, 1.0))


class RVMMattingEngine:
    """Recurrent ONNX Runtime human video matting engine.

    Runs on CPUExecutionProvider across Intel macOS (x86_64), Apple Silicon,
    Linux, and Windows without PyTorch or GPU driver dependencies.
    """

    def __init__(self, config: MatteConfig, quiet: bool = False) -> None:
        self.config = config
        use_cuda = os.environ.get("STUDIO_BACKDROP_CUDA") == "1"
        use_fp16 = use_cuda and os.environ.get("STUDIO_BACKDROP_FP16", "1") != "0"
        model_key = resolve_model_key(config.backbone, prefer_fp16=use_fp16)
        self.model_path: Path = ensure_model(model_key, quiet=quiet)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        cpu_count = os.cpu_count() or 4
        if config.threads is not None and config.threads > 0:
            intra = config.threads
        else:
            intra = max(1, min(cpu_count, 8))
        sess_opts.intra_op_num_threads = intra
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        providers: list = ["CPUExecutionProvider"]
        if use_cuda:
            # Tune NVIDIA CUDA Execution Provider for Tensor Core max throughput on T4/L4/A10G:
            # EXHAUSTIVE benchmarks cuDNN kernels once on frame 0 (~0.4s) then runs ~25-40% faster
            # across all remaining video frames.
            cuda_opts = {
                "device_id": 0,
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "EXHAUSTIVE",
                "cudnn_conv_use_max_workspace": "1",
                "do_copy_in_default_stream": True,
            }
            providers.insert(0, ("CUDAExecutionProvider", cuda_opts))
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=providers,
        )
        if use_cuda and "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("Could not initialize the requested CUDA execution provider")
        self._input_names = [i.name for i in self.session.get_inputs()]
        self._output_names = [o.name for o in self.session.get_outputs()]
        src_type = self.session.get_inputs()[0].type
        self.is_fp16: bool = "float16" in str(src_type).lower()
        self._rec: list[np.ndarray] = []
        self.reset()

    def reset(self) -> None:
        """Reset recurrent temporal hidden states (call before each new video)."""
        dt = np.float16 if self.is_fp16 else np.float32
        self._rec = [np.zeros((1, 1, 1, 1), dtype=dt) for _ in range(4)]

    def prepare_matte_input(
        self, frame_rgb_u8: np.ndarray, matte_w: int, matte_h: int
    ) -> np.ndarray:
        """Downscale frame to ONNX matte resolution only when larger than matte_max_side."""
        h, w = frame_rgb_u8.shape[:2]
        if w == matte_w and h == matte_h:
            return frame_rgb_u8
        return np.asarray(
            Image.fromarray(frame_rgb_u8, mode="RGB").resize(
                (matte_w, matte_h), Image.Resampling.BILINEAR
            ),
            dtype=np.uint8,
        )

    def step(
        self,
        frame_rgb_u8: np.ndarray,
        downsample_ratio: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run one temporal matting step on an HxWx3 uint8 RGB frame.

        Returns:
            fgr: (H, W, 3) float32 predicted de-spilled foreground in [0, 1]
            pha: (H, W, 1) float32 alpha matte in [0, 1]
        """
        dt = np.float16 if self.is_fp16 else np.float32
        src_nchw = (
            np.transpose(frame_rgb_u8, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
            * (1.0 / 255.0)
        ).astype(dt, copy=False)
        dsr = np.array([downsample_ratio], dtype=np.float32)

        inputs = {
            "src": src_nchw,
            "r1i": self._rec[0],
            "r2i": self._rec[1],
            "r3i": self._rec[2],
            "r4i": self._rec[3],
            "downsample_ratio": dsr,
        }
        fgr, pha, r1o, r2o, r3o, r4o = self.session.run(None, inputs)
        self._rec = [r1o, r2o, r3o, r4o]

        fgr_hw3 = np.clip(np.transpose(fgr[0], (1, 2, 0)).astype(np.float32, copy=False), 0.0, 1.0)
        pha_hw1 = np.clip(np.transpose(pha[0], (1, 2, 0)).astype(np.float32, copy=False), 0.0, 1.0)
        return fgr_hw3, pha_hw1

    def warmup_on_frame(self, frame_rgb_u8: np.ndarray, downsample_ratio: float) -> None:
        """Prime recurrent memory on frame 0 so the first frame is as crisp as frame 10."""
        passes = max(0, int(self.config.warmup_passes))
        for _ in range(passes):
            self.step(frame_rgb_u8, downsample_ratio)


def _dilate_1px(mask: np.ndarray) -> np.ndarray:
    """Fast 4-neighbor + diagonal 1-pixel binary dilation using pure NumPy slices."""
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    out[1:, 1:] |= mask[:-1, :-1]
    out[1:, :-1] |= mask[:-1, 1:]
    out[:-1, 1:] |= mask[1:, :-1]
    out[:-1, :-1] |= mask[1:, 1:]
    return out


def composite_frame(
    src_rgb_u8: np.ndarray,
    fgr_hw3: np.ndarray,
    pha_hw1: np.ndarray,
    bg_source: np.ndarray | Image.Image,
    white_despill: bool = True,
    edge_tightness: float = 0.0,
    return_pil: bool = False,
) -> np.ndarray | Image.Image:
    """High-speed, zero-distortion compositing using C-accelerated Pillow + edge-only de-spill.

    Supports both native-resolution mattes (1:1) and decoupled mattes (e.g. 1080p matte
    composited onto a full 4K 3840x2160 native frame):
    - Solid subject interior (`pha >= 0.98`) preserves 100% original camera pixels (`src`).
    - Only the ~1-3% semi-transparent edge pixels run float32 de-spill math, cutting 4K
      compositing time by ~10x and eliminating gigabytes of temporary float32 allocations.
    """
    full_h, full_w = src_rgb_u8.shape[:2]
    mh, mw = pha_hw1.shape[:2]

    # Normalize background to PIL Image (fast zero-copy when caller pre-caches PIL Image)
    if isinstance(bg_source, Image.Image):
        bg_pil = bg_source
    elif bg_source.dtype == np.uint8:
        bg_pil = Image.fromarray(bg_source, mode="RGB")
    else:
        bg_u8 = np.clip(np.rint(bg_source * 255.0), 0, 255).astype(np.uint8)
        bg_pil = Image.fromarray(bg_u8, mode="RGB")

    # 1. Clean alpha & run white-wall despill at matte resolution (~4x fewer pixels on 4K)
    alpha = pha_hw1[..., 0].copy()
    alpha[alpha < 0.02] = 0.0
    alpha[alpha >= 0.98] = 1.0

    edge_m = (alpha > 0.0) & (alpha < 1.0)

    if abs(edge_tightness) > 1e-3 and np.any(edge_m):
        tight = float(np.clip(edge_tightness, -1.0, 1.0))
        gamma = 1.0 + tight * 0.45
        alpha[edge_m] = np.power(alpha[edge_m], gamma)

    if white_despill:
        fringe = (alpha > 0.02) & (alpha < 0.55)
        fy, fx = np.nonzero(fringe)
        if fy.size:
            if mh == full_h and mw == full_w:
                sy, sx = fy, fx
            else:
                sy = np.minimum((fy * full_h) // mh, full_h - 1)
                sx = np.minimum((fx * full_w) // mw, full_w - 1)
            s = src_rgb_u8[sy, sx].astype(np.float32) * (1.0 / 255.0)
            f = fgr_hw3[fy, fx]
            sl = 0.299 * s[:, 0] + 0.587 * s[:, 1] + 0.114 * s[:, 2]
            fl = 0.299 * f[:, 0] + 0.587 * f[:, 1] + 0.114 * f[:, 2]
            we = np.clip((sl - 0.80) * 5.0, 0.0, 1.0) * np.clip(
                (sl - fl - 0.12) * 3.0, 0.0, 1.0
            )
            alpha[fy, fx] *= 1.0 - 0.35 * we

    # 2. Build foreground image: 100% untouched `src_rgb_u8` inside solid interior,
    #    with RVM's de-spilled `fgr` patched strictly onto the thin edge ring.
    fg_u8 = src_rgb_u8.copy()
    if mh == full_h and mw == full_w:
        ey, ex = np.nonzero(edge_m)
        if ey.size:
            a_e = alpha[ey, ex, None]
            sm = np.clip((a_e - 0.90) * 12.5, 0.0, 1.0)
            s_e = src_rgb_u8[ey, ex].astype(np.float32) * (1.0 / 255.0)
            fg_e = sm * s_e + (1.0 - sm) * fgr_hw3[ey, ex]
            fg_u8[ey, ex] = np.clip(np.rint(fg_e * 255.0), 0, 255).astype(np.uint8)
        alpha_u8 = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
        alpha_pil = Image.fromarray(alpha_u8, mode="L")
    else:
        # Decoupled matte (e.g. 1080p matte -> full 4K frame):
        # Patch edge pixels + 1px outer background border (never touching solid interior >= 0.98)
        # so bilinear upsampling of alpha never leaks white-wall `src` pixels at hair boundaries.
        outer_halo = _dilate_1px(alpha > 0.0) & (alpha == 0.0)
        patch_m = edge_m | outer_halo
        py, px = np.nonzero(patch_m)
        if py.size:
            # Blend smoothly toward src on high-alpha edge (0.90..0.98), pure fgr below 0.90
            a_p = alpha[py, px, None]
            sm = np.clip((a_p - 0.90) * 12.5, 0.0, 1.0)
            sy0 = np.minimum((py * full_h) // mh, full_h - 1)
            sx0 = np.minimum((px * full_w) // mw, full_w - 1)
            s_p = src_rgb_u8[sy0, sx0].astype(np.float32) * (1.0 / 255.0)
            fg_p = np.clip(np.rint((sm * s_p + (1.0 - sm) * fgr_hw3[py, px]) * 255.0), 0, 255).astype(np.uint8)

            # Map each matte pixel (py, px) onto its exact corresponding block in full-res fg_u8
            scale_y = full_h / float(mh)
            scale_x = full_w / float(mw)
            if full_h == mh * 2 and full_w == mw * 2:
                # Exact 2x fast path (e.g. 3840x2160 <-> 1920x1080)
                y2 = py * 2
                x2 = px * 2
                fg_u8[y2, x2] = fg_p
                fg_u8[y2, x2 + 1] = fg_p
                fg_u8[y2 + 1, x2] = fg_p
                fg_u8[y2 + 1, x2 + 1] = fg_p
            else:
                # General non-2x upscale path (e.g. 2560x1440 or 4096x2160)
                patch_img = Image.fromarray(
                    np.clip(np.rint(fgr_hw3 * 255.0), 0, 255).astype(np.uint8),
                    mode="RGB",
                ).resize((full_w, full_h), Image.Resampling.BILINEAR)
                patch_mask = Image.fromarray(
                    (patch_m.astype(np.uint8) * 255), mode="L"
                ).resize((full_w, full_h), Image.Resampling.NEAREST)
                fg_pil_tmp = Image.fromarray(fg_u8, mode="RGB")
                fg_pil_tmp.paste(patch_img, mask=patch_mask)
                fg_u8 = np.asarray(fg_pil_tmp, dtype=np.uint8)

        alpha_u8_small = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
        alpha_pil = Image.fromarray(alpha_u8_small, mode="L").resize(
            (full_w, full_h), Image.Resampling.BILINEAR
        )

    # 3. C-accelerated full-resolution composite (exact src where alpha==255, exact bg where alpha==0)
    comp_pil = Image.composite(Image.fromarray(fg_u8, mode="RGB"), bg_pil, alpha_pil)
    if return_pil:
        return comp_pil
    return np.asarray(comp_pil, dtype=np.uint8)
