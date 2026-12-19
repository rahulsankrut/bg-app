"""Robust Video Matting (RVM) ONNX inference and white-wall-aware compositing."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort

from .models import ensure_model

SPEED_PROFILES: dict[str, tuple[str, int]] = {
    # profile -> (backbone, target_internal_long_side_px)
    "fast": ("mobilenetv3", 384),
    "balanced": ("mobilenetv3", 512),
    "quality": ("resnet50", 512),
}


@dataclass(frozen=True)
class MatteConfig:
    speed: str = "balanced"
    backbone_override: Optional[str] = None
    downsample_ratio_override: Optional[float] = None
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

    def downsample_ratio_for(self, width: int, height: int) -> float:
        if self.downsample_ratio_override is not None:
            return float(np.clip(self.downsample_ratio_override, 0.1, 1.0))
        target_long = SPEED_PROFILES.get(self.speed, ("mobilenetv3", 512))[1]
        max_dim = max(width, height, 1)
        ratio = min(target_long / float(max_dim), 1.0)
        return float(np.clip(ratio, 0.125, 1.0))


class RVMMattingEngine:
    """Recurrent ONNX Runtime human video matting engine.

    Runs on CPUExecutionProvider across Intel macOS (x86_64), Apple Silicon,
    Linux, and Windows without PyTorch or GPU driver dependencies.
    """

    def __init__(self, config: MatteConfig, quiet: bool = False) -> None:
        self.config = config
        self.model_path: Path = ensure_model(config.backbone, quiet=quiet)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        cpu_count = os.cpu_count() or 4
        if config.threads is not None and config.threads > 0:
            intra = config.threads
        else:
            # Leave headroom on laptops during batch jobs while saturating AVX/SIMD cores
            intra = max(1, min(cpu_count, 8))
        sess_opts.intra_op_num_threads = intra
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = [i.name for i in self.session.get_inputs()]
        self._output_names = [o.name for o in self.session.get_outputs()]
        self._rec: list[np.ndarray] = []
        self.reset()

    def reset(self) -> None:
        """Reset recurrent temporal hidden states (call before each new video)."""
        self._rec = [np.zeros((1, 1, 1, 1), dtype=np.float32) for _ in range(4)]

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
        # Convert HWC uint8 [0..255] -> NCHW float32 [0..1]
        src_nchw = (
            np.transpose(frame_rgb_u8, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
            * (1.0 / 255.0)
        )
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

        fgr_hw3 = np.clip(np.transpose(fgr[0], (1, 2, 0)), 0.0, 1.0)
        pha_hw1 = np.clip(np.transpose(pha[0], (1, 2, 0)), 0.0, 1.0)
        return fgr_hw3, pha_hw1

    def warmup_on_frame(self, frame_rgb_u8: np.ndarray, downsample_ratio: float) -> None:
        """Prime recurrent memory on frame 0 so the first frame is as crisp as frame 10."""
        passes = max(0, int(self.config.warmup_passes))
        for _ in range(passes):
            self.step(frame_rgb_u8, downsample_ratio)


def composite_frame(
    src_rgb_u8: np.ndarray,
    fgr_hw3: np.ndarray,
    pha_hw1: np.ndarray,
    bg_hw3: np.ndarray,
    white_despill: bool = True,
    edge_tightness: float = 0.0,
) -> np.ndarray:
    """Composite untouched speaker pixels + de-spilled hair edges over `bg_hw3`.

    Guarantees:
    - Solid subject interior (`pha >= 0.98`) uses 100% original camera pixels (`src`).
    - Semi-transparent edges (`0 < pha < 0.98`) blend seamlessly to RVM's de-spilled
      foreground (`fgr`) so white-wall filming does not leave a glowing halo.
    """
    src_f = src_rgb_u8.astype(np.float32) * (1.0 / 255.0)
    alpha = pha_hw1.copy()

    # Clean tiny background matte noise floor (< 2%) and snap solid interior (>= 98%)
    # so background never bleeds 1-2% into the speaker's face/clothes.
    alpha[alpha < 0.02] = 0.0
    alpha[alpha >= 0.98] = 1.0

    # Optional alpha tightness curve (-1.0 softer .. +1.0 tighter)
    if abs(edge_tightness) > 1e-3:
        tight = float(np.clip(edge_tightness, -1.0, 1.0))
        gamma = 1.0 + tight * 0.45
        alpha = np.power(np.clip(alpha, 0.0, 1.0), gamma)

    # Exact-interior preservation:
    # For pha >= 0.98 -> solid_mask = 1.0 (100% original untouched camera pixels).
    # For pha <= 0.90 -> solid_mask = 0.0 (uses RVM's color-de-spilled `fgr`).
    solid_mask = np.clip((alpha - 0.90) * 12.5, 0.0, 1.0)
    fg = solid_mask * src_f + (1.0 - solid_mask) * fgr_hw3

    if white_despill:
        # On white-wall recordings, very thin semi-transparent fringes (0.02 < alpha < 0.60)
        # can occasionally pick up residual white luminance. Gently damp alpha where the
        # source pixel is near-white and far brighter than RVM's predicted foreground.
        src_lum = (
            0.299 * src_f[..., 0:1]
            + 0.587 * src_f[..., 1:2]
            + 0.114 * src_f[..., 2:3]
        )
        fgr_lum = (
            0.299 * fgr_hw3[..., 0:1]
            + 0.587 * fgr_hw3[..., 1:2]
            + 0.114 * fgr_hw3[..., 2:3]
        )
        fringe = (alpha > 0.02) & (alpha < 0.55)
        white_excess = np.clip((src_lum - 0.80) * 5.0, 0.0, 1.0) * np.clip(
            (src_lum - fgr_lum - 0.12) * 3.0, 0.0, 1.0
        )
        alpha = np.where(fringe, alpha * (1.0 - 0.35 * white_excess), alpha)

    out_f = fg * alpha + bg_hw3 * (1.0 - alpha)
    return np.clip(np.rint(out_f * 255.0), 0, 255).astype(np.uint8)
