"""GPU-native zero-copy RVM ONNX IO-Binding + 4K CUDA compositing pipeline.

Used ONLY in CUDA cloud environments (e.g. Modal L4/T4/A10G containers where
`STUDIO_BACKDROP_CUDA=1` and PyTorch CUDA are installed). Local Intel/Apple
Silicon Macs never import or require PyTorch and continue using the lightweight
CPU/Pillow `matte.py` pipeline.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
from PIL import Image


def is_gpu_compositor_available() -> bool:
    """Return True when CUDA mode is enabled and PyTorch CUDA is usable."""
    if os.environ.get("STUDIO_BACKDROP_CUDA") != "1":
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def torch_composite_frame(
    src_u8_hw3,
    matte_in_nchw,
    fgr_nchw,
    pha_nchw,
    bg_u8_hw3,
    white_despill: bool = True,
    edge_tightness: float = 0.0,
):
    """Device-agnostic PyTorch compositor matching `matte.composite_frame` semantics.

    Guarantees:
    - Solid subject interior (`alpha_u8 == 255`): 100% bit-identical original `src_u8_hw3` pixels.
    - Pure background (`alpha_u8 == 0`): 100% bit-identical `bg_u8_hw3` pixels.
    - Hair/shoulder transition boundary: white-wall edge de-spill + 1px halo-free dilation.
    """
    import torch
    import torch.nn.functional as F

    full_h, full_w = int(src_u8_hw3.shape[0]), int(src_u8_hw3.shape[1])
    mh, mw = int(pha_nchw.shape[2]), int(pha_nchw.shape[3])

    alpha = pha_nchw[0, 0].clamp(0.0, 1.0)
    alpha = torch.where(alpha < 0.02, torch.zeros_like(alpha), alpha)
    alpha = torch.where(alpha >= 0.98, torch.ones_like(alpha), alpha)
    edge_m = (alpha > 0.0) & (alpha < 1.0)

    if abs(edge_tightness) > 1e-3:
        tight = float(max(-1.0, min(1.0, edge_tightness)))
        gamma = 1.0 + tight * 0.45
        alpha = torch.where(edge_m, alpha.clamp(min=1e-6).pow(gamma), alpha)

    fgr_clamped = fgr_nchw[0].clamp(0.0, 1.0)  # (3, mh, mw)
    if white_despill:
        src_m = matte_in_nchw[0]  # (3, mh, mw) in [0, 1]
        sl = 0.299 * src_m[0] + 0.587 * src_m[1] + 0.114 * src_m[2]
        fl = 0.299 * fgr_clamped[0] + 0.587 * fgr_clamped[1] + 0.114 * fgr_clamped[2]
        fringe = (alpha > 0.02) & (alpha < 0.55)
        we = ((sl - 0.80) * 5.0).clamp(0.0, 1.0) * ((sl - fl - 0.12) * 3.0).clamp(0.0, 1.0)
        alpha = torch.where(fringe, alpha * (1.0 - 0.35 * we), alpha)

    # Blend smoothly toward src on high-alpha edge (0.90..0.98), pure de-spilled fgr below 0.90
    sm = ((alpha - 0.90) * 12.5).clamp(0.0, 1.0).unsqueeze(0)  # (1, mh, mw)
    fg_edge_m = (sm * matte_in_nchw[0] + (1.0 - sm) * fgr_clamped).unsqueeze(0)  # (1, 3, mh, mw)
    fg_edge_u8_m = (fg_edge_m * 255.0).round().clamp(0.0, 255.0).to(torch.uint8)

    if mh == full_h and mw == full_w:
        alpha_full = alpha
        fg_edge_hw3 = fg_edge_u8_m[0].permute(1, 2, 0)
        patch_full = edge_m.unsqueeze(-1)
    else:
        # 1px 8-neighbor outer halo dilation on GPU via 3x3 max_pool2d so upscaled bilinear alpha
        # never samples raw white-wall `src` pixels at hair edges.
        fg_mask_4d = (alpha > 0.0).to(torch.float32).unsqueeze(0).unsqueeze(0)
        dilated = F.max_pool2d(fg_mask_4d, kernel_size=3, stride=1, padding=1) > 0.5
        patch_m = (edge_m.unsqueeze(0).unsqueeze(0)) | (dilated & (alpha.unsqueeze(0).unsqueeze(0) == 0.0))

        patch_full = (
            F.interpolate(patch_m.to(torch.float32), size=(full_h, full_w), mode="nearest")[0, 0] > 0.5
        ).unsqueeze(-1)

        if full_h == mh * 2 and full_w == mw * 2:
            fg_edge_full = F.interpolate(
                fg_edge_u8_m.to(torch.float32), size=(full_h, full_w), mode="nearest"
            )[0].permute(1, 2, 0).to(torch.uint8)
        else:
            fg_edge_full = (
                F.interpolate(fg_edge_m, size=(full_h, full_w), mode="bilinear", align_corners=False)[0]
                .permute(1, 2, 0)
                .mul(255.0)
                .round()
                .clamp(0.0, 255.0)
                .to(torch.uint8)
            )
        fg_edge_hw3 = fg_edge_full
        alpha_full = F.interpolate(
            alpha.unsqueeze(0).unsqueeze(0),
            size=(full_h, full_w),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

    alpha_u8 = (alpha_full.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    fg_u8 = torch.where(patch_full, fg_edge_hw3, src_u8_hw3)

    a_f = alpha_u8.to(torch.float32).unsqueeze(-1) * (1.0 / 255.0)
    blended = (
        fg_u8.to(torch.float32) * a_f + bg_u8_hw3.to(torch.float32) * (1.0 - a_f)
    ).round().clamp(0.0, 255.0).to(torch.uint8)

    # Bit-exact interior and background guarantees
    solid_fg = (alpha_u8 == 255).unsqueeze(-1)
    pure_bg = (alpha_u8 == 0).unsqueeze(-1)
    return torch.where(solid_fg, src_u8_hw3, torch.where(pure_bg, bg_u8_hw3, blended))


class CudaRVMCompositor:
    """Zero-copy GPU pipeline combining ONNX Runtime CUDA IO-Binding + PyTorch CUDA compositing.

    Keeps the background frame, RVM recurrent states (r1..r4), downscaled matte input,
    predicted fgr/pha tensors, edge de-spill, and full-res 4K compositing 100% resident
    in GPU VRAM. Only raw uint8 input frames and finished uint8 output frames cross PCIe
    via pinned host staging buffers.
    """

    def __init__(
        self,
        engine,
        full_w: int,
        full_h: int,
        matte_w: int,
        matte_h: int,
        downsample_ratio: float,
        white_despill: bool = True,
        edge_tightness: float = 0.0,
        static_bg_pil: Optional[Image.Image] = None,
    ) -> None:
        import onnxruntime as ort
        import torch

        self._ort = ort
        self._torch = torch
        self._device = torch.device("cuda:0")
        self._session = engine.session
        self._warmup_passes = max(0, int(engine.config.warmup_passes))
        self.full_w = int(full_w)
        self.full_h = int(full_h)
        self.matte_w = int(matte_w)
        self.matte_h = int(matte_h)
        self.downsample_ratio = float(downsample_ratio)
        self.white_despill = bool(white_despill)
        self.edge_tightness = float(edge_tightness)

        # Pre-allocate pinned host buffers for fast DMA upload/download
        self._pin_in = torch.empty((self.full_h, self.full_w, 3), dtype=torch.uint8, pin_memory=True)
        self._pin_out = torch.empty((self.full_h, self.full_w, 3), dtype=torch.uint8, pin_memory=True)
        self._pin_in_np = self._pin_in.numpy()
        self._pin_out_np = self._pin_out.numpy()

        # Pre-allocate GPU output buffers for fgr and pha (bound directly via data_ptr)
        self._fgr_gpu = torch.empty(
            (1, 3, self.matte_h, self.matte_w), dtype=torch.float32, device=self._device
        ).contiguous()
        self._pha_gpu = torch.empty(
            (1, 1, self.matte_h, self.matte_w), dtype=torch.float32, device=self._device
        ).contiguous()

        # Keep downsample_ratio on CPU (4-byte shape scalar) to avoid extra device copy
        self._dsr_ort = ort.OrtValue.ortvalue_from_numpy(
            np.array([self.downsample_ratio], dtype=np.float32), "cpu", 0
        )

        # Upload static background image ONCE to GPU VRAM
        self._static_bg_gpu = None
        if static_bg_pil is not None:
            bg_np = np.asarray(static_bg_pil, dtype=np.uint8)
            self._static_bg_gpu = torch.from_numpy(bg_np.copy()).to(self._device)

        self._rec_ort: list = []
        self._warmed_up = False
        self.reset()

    def reset(self) -> None:
        zero = np.zeros((1, 1, 1, 1), dtype=np.float32)
        self._rec_ort = [
            self._ort.OrtValue.ortvalue_from_numpy(zero, "cuda", 0) for _ in range(4)
        ]
        self._warmed_up = False

    def _run_ort_step(self, matte_in_nchw) -> None:
        io = self._session.io_binding()
        io.bind_input(
            name="src",
            device_type="cuda",
            device_id=0,
            element_type=np.float32,
            shape=(1, 3, self.matte_h, self.matte_w),
            buffer_ptr=matte_in_nchw.data_ptr(),
        )
        io.bind_ortvalue_input("r1i", self._rec_ort[0])
        io.bind_ortvalue_input("r2i", self._rec_ort[1])
        io.bind_ortvalue_input("r3i", self._rec_ort[2])
        io.bind_ortvalue_input("r4i", self._rec_ort[3])
        io.bind_ortvalue_input("downsample_ratio", self._dsr_ort)

        io.bind_output(
            name="fgr",
            device_type="cuda",
            device_id=0,
            element_type=np.float32,
            shape=(1, 3, self.matte_h, self.matte_w),
            buffer_ptr=self._fgr_gpu.data_ptr(),
        )
        io.bind_output(
            name="pha",
            device_type="cuda",
            device_id=0,
            element_type=np.float32,
            shape=(1, 1, self.matte_h, self.matte_w),
            buffer_ptr=self._pha_gpu.data_ptr(),
        )
        io.bind_output("r1o", "cuda", 0)
        io.bind_output("r2o", "cuda", 0)
        io.bind_output("r3o", "cuda", 0)
        io.bind_output("r4o", "cuda", 0)

        # Ensure PyTorch's CUDA resize finished before ORT reads `matte_in_nchw`
        self._torch.cuda.synchronize()
        self._session.run_with_iobinding(io)
        io.synchronize_outputs()
        outs = io.get_outputs()
        self._rec_ort = list(outs[2:6])

    def process_frame_bytes(
        self, raw_rgb_bytes: bytes, dynamic_bg_pil: Optional[Image.Image] = None
    ) -> bytes:
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            src_view = np.frombuffer(raw_rgb_bytes, dtype=np.uint8).reshape(
                (self.full_h, self.full_w, 3)
            )
            np.copyto(self._pin_in_np, src_view)
            src_gpu = self._pin_in.to(self._device, non_blocking=True)

            src_nchw = src_gpu.permute(2, 0, 1).unsqueeze(0).to(torch.float32) * (1.0 / 255.0)
            if self.matte_h != self.full_h or self.matte_w != self.full_w:
                matte_in = F.interpolate(
                    src_nchw,
                    size=(self.matte_h, self.matte_w),
                    mode="bilinear",
                    align_corners=False,
                ).contiguous()
            else:
                matte_in = src_nchw.contiguous()

            if not self._warmed_up:
                for _ in range(self._warmup_passes):
                    self._run_ort_step(matte_in)
                self._warmed_up = True

            self._run_ort_step(matte_in)

            if self._static_bg_gpu is not None:
                bg_gpu = self._static_bg_gpu
            else:
                assert dynamic_bg_pil is not None
                bg_np = np.asarray(dynamic_bg_pil, dtype=np.uint8)
                bg_gpu = torch.from_numpy(bg_np.copy()).to(self._device)

            comp_gpu = torch_composite_frame(
                src_u8_hw3=src_gpu,
                matte_in_nchw=matte_in,
                fgr_nchw=self._fgr_gpu,
                pha_nchw=self._pha_gpu,
                bg_u8_hw3=bg_gpu,
                white_despill=self.white_despill,
                edge_tightness=self.edge_tightness,
            )
            self._pin_out.copy_(comp_gpu)
            return self._pin_out_np.tobytes()
