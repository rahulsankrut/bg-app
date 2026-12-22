"""GPU-native zero-copy NV12 + FP16 Tensor Core RVM IO-Binding & 4K CUDA compositor.

Used ONLY in CUDA cloud environments (e.g. Modal T4/L4/A10G containers where
`STUDIO_BACKDROP_CUDA=1` and PyTorch CUDA are installed). Local Intel/Apple
Silicon Macs never import or require PyTorch and continue using the lightweight
CPU/Pillow `matte.py` pipeline.

Key GPU productivity optimizations:
1. Native NV12 pipeline (12.4 MB/frame at 4K instead of 24.9 MB RGB24):
   - Cuts FFmpeg pipe + PCIe DMA traffic in HALF.
   - Eliminates 100% of CPU `swscale` NV12<->RGB24 conversions on both decode & encode.
   - Preserves 100% BIT-IDENTICAL original Y and UV bytes inside the solid speaker
     interior (`alpha_u8 == 255`) with zero RGB<->YUV round-trip rounding error!
2. Zero-copy pinned host ring buffers (`readinto` on decode, `memoryview` write on encode):
   - Eliminates ~930 GB of temporary Python bytes allocations & memcpys on a 10-min 4K video.
3. FP16 Tensor Core ONNX Runtime IO-Binding:
   - Keeps background planes, RVM recurrent states (r1..r4), downscaled matte input,
     fgr/pha outputs, white-wall despill, and 4K compositing 100% resident in GPU VRAM.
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


def rgb_u8_to_bt709_nv12_tensors(rgb_u8_hw3):
    """Convert an (H, W, 3) uint8 sRGB tensor to BT.709 limited-range NV12 planes on device.

    Returns:
        y_u8: (H, W) uint8 luma in [16..235]
        uv_u8: (H//2, W//2, 2) uint8 interleaved chroma in [16..240]
    """
    import torch
    import torch.nn.functional as F

    rgb_f = rgb_u8_hw3.to(torch.float32) * (1.0 / 255.0)
    r, g, b = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]
    y_u8 = (16.0 + 219.0 * (0.2126 * r + 0.7152 * g + 0.0722 * b)).round().clamp(16.0, 235.0).to(torch.uint8)

    # 2x2 box downsample RGB for 4:2:0 chroma
    rgb_half = F.avg_pool2d(rgb_f.permute(2, 0, 1).unsqueeze(0), kernel_size=2, stride=2)[0]
    rh, gh, bh = rgb_half[0], rgb_half[1], rgb_half[2]
    u_u8 = (128.0 + 224.0 * (-0.114572 * rh - 0.385428 * gh + 0.5 * bh)).round().clamp(16.0, 240.0).to(torch.uint8)
    v_u8 = (128.0 + 224.0 * (0.5 * rh - 0.454153 * gh - 0.045847 * bh)).round().clamp(16.0, 240.0).to(torch.uint8)
    uv_u8 = torch.stack((u_u8, v_u8), dim=-1).contiguous()
    return y_u8.contiguous(), uv_u8


def nv12_to_rgb_nchw_bt709(y_u8_hw, uv_u8_half, out_h: int, out_w: int, out_dtype):
    """Convert BT.709 limited-range NV12 planes directly to (1, 3, out_h, out_w) RGB [0, 1] on GPU."""
    import torch
    import torch.nn.functional as F

    full_h, full_w = int(y_u8_hw.shape[0]), int(y_u8_hw.shape[1])
    y_4d = y_u8_hw.to(torch.float16).unsqueeze(0).unsqueeze(0)
    if full_h != out_h or full_w != out_w:
        y_m = F.interpolate(y_4d, size=(out_h, out_w), mode="bilinear", align_corners=False)[0, 0]
    else:
        y_m = y_4d[0, 0]

    uv_4d = uv_u8_half.permute(2, 0, 1).unsqueeze(0).to(torch.float16)  # (1, 2, H/2, W/2)
    uv_m = F.interpolate(uv_4d, size=(out_h, out_w), mode="bilinear", align_corners=False)[0]  # (2, mh, mw)

    y = (y_m - 16.0) * (1.0 / 219.0)
    u = (uv_m[0] - 128.0) * (1.0 / 224.0)
    v = (uv_m[1] - 128.0) * (1.0 / 224.0)

    r = (y + 1.5748 * v).clamp(0.0, 1.0)
    g = (y - 0.187324 * u - 0.468124 * v).clamp(0.0, 1.0)
    b = (y + 1.8556 * u).clamp(0.0, 1.0)
    return torch.stack((r, g, b), dim=0).unsqueeze(0).to(out_dtype).contiguous()


def torch_composite_nv12_frame(
    y_in_u8,
    uv_in_u8,
    matte_in_nchw,
    fgr_nchw,
    pha_nchw,
    bg_y_u8,
    bg_uv_u8,
    white_despill: bool = True,
    edge_tightness: float = 0.0,
):
    """Ultra-fast FP16 GPU NV12 compositor matching `matte.composite_frame` semantics.

    Guarantees:
    - Solid subject interior (`alpha_u8 == 255`): 100% BIT-IDENTICAL original decoded `Y_in` & `UV_in`.
    - Pure background (`alpha_u8 == 0`): 100% BIT-IDENTICAL precomputed BT.709 `bg_y` & `bg_uv`.
    - Hair/shoulder transition boundary: white-wall edge de-spill + 1px halo-free dilation in FP16.
    """
    import torch
    import torch.nn.functional as F

    full_h, full_w = int(y_in_u8.shape[0]), int(y_in_u8.shape[1])
    half_h, half_w = full_h // 2, full_w // 2
    mh, mw = int(pha_nchw.shape[2]), int(pha_nchw.shape[3])

    alpha = pha_nchw[0, 0].to(torch.float32).clamp(0.0, 1.0)
    alpha = torch.where(alpha < 0.02, torch.zeros_like(alpha), alpha)
    alpha = torch.where(alpha >= 0.98, torch.ones_like(alpha), alpha)
    edge_m = (alpha > 0.0) & (alpha < 1.0)

    if abs(edge_tightness) > 1e-3:
        tight = float(max(-1.0, min(1.0, edge_tightness)))
        gamma = 1.0 + tight * 0.45
        alpha = torch.where(edge_m, alpha.clamp(min=1e-6).pow(gamma), alpha)

    fgr_clamped = fgr_nchw[0].to(torch.float32).clamp(0.0, 1.0)  # (3, mh, mw)
    src_m = matte_in_nchw[0].to(torch.float32)  # (3, mh, mw) in [0, 1]

    if white_despill:
        sl = 0.299 * src_m[0] + 0.587 * src_m[1] + 0.114 * src_m[2]
        fl = 0.299 * fgr_clamped[0] + 0.587 * fgr_clamped[1] + 0.114 * fgr_clamped[2]
        fringe = (alpha > 0.02) & (alpha < 0.55)
        we = ((sl - 0.80) * 5.0).clamp(0.0, 1.0) * ((sl - fl - 0.12) * 3.0).clamp(0.0, 1.0)
        alpha = torch.where(fringe, alpha * (1.0 - 0.35 * we), alpha)

    # Blend smoothly toward src on high-alpha edge (0.90..0.98), pure de-spilled fgr below 0.90
    sm = ((alpha - 0.90) * 12.5).clamp(0.0, 1.0).unsqueeze(0)  # (1, mh, mw)
    fg_edge_rgb = sm * src_m + (1.0 - sm) * fgr_clamped  # (3, mh, mw) in [0, 1]

    # Convert de-spilled edge foreground directly to BT.709 Y, U, V at matte res (4x fewer pixels on 4K!)
    er, eg, eb = fg_edge_rgb[0], fg_edge_rgb[1], fg_edge_rgb[2]
    fg_y_m = (16.0 + 219.0 * (0.2126 * er + 0.7152 * eg + 0.0722 * eb)).clamp(16.0, 235.0)
    fg_u_m = (128.0 + 224.0 * (-0.114572 * er - 0.385428 * eg + 0.5 * eb)).clamp(16.0, 240.0)
    fg_v_m = (128.0 + 224.0 * (0.5 * er - 0.454153 * eg - 0.045847 * eb)).clamp(16.0, 240.0)

    if mh == full_h and mw == full_w:
        alpha_full = alpha.to(torch.float16)
        patch_y_full = edge_m
        fg_y_full = fg_y_m.to(torch.float16)
    else:
        # 1px 8-neighbor outer halo dilation on GPU via 3x3 max_pool2d
        fg_mask_4d = (alpha > 0.0).to(torch.float16).unsqueeze(0).unsqueeze(0)
        dilated = F.max_pool2d(fg_mask_4d, kernel_size=3, stride=1, padding=1) > 0.5
        patch_m = (edge_m.unsqueeze(0).unsqueeze(0)) | (dilated & (alpha.unsqueeze(0).unsqueeze(0) == 0.0))

        patch_y_full = (
            F.interpolate(patch_m.to(torch.float16), size=(full_h, full_w), mode="nearest")[0, 0] > 0.5
        )
        interp_mode = "nearest" if (full_h == mh * 2 and full_w == mw * 2) else "bilinear"
        interp_kw = {} if interp_mode == "nearest" else {"align_corners": False}
        fg_y_full = F.interpolate(
            fg_y_m.to(torch.float16).unsqueeze(0).unsqueeze(0),
            size=(full_h, full_w),
            mode=interp_mode,
            **interp_kw,
        )[0, 0]
        alpha_full = F.interpolate(
            alpha.to(torch.float16).unsqueeze(0).unsqueeze(0),
            size=(full_h, full_w),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

    # --- Full-res Luma (Y) composite in FP16 with bit-exact interior & background ---
    alpha_u8 = (alpha_full.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    a_y = alpha_u8.to(torch.float16) * (1.0 / 255.0)
    fg_y_src = torch.where(patch_y_full, fg_y_full, y_in_u8.to(torch.float16))
    y_blend = (fg_y_src * a_y + bg_y_u8.to(torch.float16) * (1.0 - a_y)).round().clamp(16.0, 235.0).to(torch.uint8)
    y_out = torch.where(alpha_u8 == 255, y_in_u8, torch.where(alpha_u8 == 0, bg_y_u8, y_blend))

    # --- Half-res Chroma (UV) composite in FP16 with bit-exact interior & background ---
    alpha_uv = F.avg_pool2d(alpha_u8.to(torch.float16).unsqueeze(0).unsqueeze(0), kernel_size=2, stride=2)[0, 0]
    alpha_uv_u8 = alpha_uv.round().to(torch.uint8)
    a_uv = (alpha_uv * (1.0 / 255.0)).unsqueeze(-1)  # (H/2, W/2, 1)

    fg_uv_m = torch.stack((fg_u_m, fg_v_m), dim=0).to(torch.float16).unsqueeze(0)  # (1, 2, mh, mw)
    if mh == half_h and mw == half_w:
        fg_uv_half = fg_uv_m[0].permute(1, 2, 0)
    else:
        fg_uv_half = F.interpolate(
            fg_uv_m, size=(half_h, half_w), mode="bilinear", align_corners=False
        )[0].permute(1, 2, 0)

    if mh == full_h and mw == full_w:
        patch_uv_4d = edge_m.to(torch.float16).unsqueeze(0).unsqueeze(0)
        patch_uv_half = (F.max_pool2d(patch_uv_4d, kernel_size=2, stride=2)[0, 0] > 0.5).unsqueeze(-1)
    else:
        patch_uv_half = (
            F.interpolate(patch_m.to(torch.float16), size=(half_h, half_w), mode="nearest")[0, 0] > 0.5
        ).unsqueeze(-1)

    fg_uv_src = torch.where(patch_uv_half, fg_uv_half, uv_in_u8.to(torch.float16))
    uv_blend = (
        (fg_uv_src * a_uv + bg_uv_u8.to(torch.float16) * (1.0 - a_uv))
        .round()
        .clamp(16.0, 240.0)
        .to(torch.uint8)
    )
    solid_uv = (alpha_uv_u8 == 255).unsqueeze(-1)
    pure_bg_uv = (alpha_uv_u8 == 0).unsqueeze(-1)
    uv_out = torch.where(solid_uv, uv_in_u8, torch.where(pure_bg_uv, bg_uv_u8, uv_blend))

    return y_out, uv_out


class CudaNV12RVMCompositor:
    """Zero-copy NV12 + FP16 Tensor Core ONNX IO-Binding + 4K CUDA compositor.

    Provides pre-allocated pinned host NV12 ring buffers so FFmpeg decode (`readinto`)
    and FFmpeg encode (`memoryview` write) transfer frames with ZERO Python allocations
    and ZERO CPU `swscale` overhead.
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
        ring_size: int = 6,
    ) -> None:
        import onnxruntime as ort
        import torch

        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

        self._ort = ort
        self._torch = torch
        self._device = torch.device("cuda:0")
        self._session = engine.session
        self._warmup_passes = max(0, int(engine.config.warmup_passes))
        self.full_w = int(full_w)
        self.full_h = int(full_h)
        self.matte_w = int(matte_w)
        self.matte_h = int(matte_h)
        self.y_bytes = self.full_h * self.full_w
        self.uv_bytes = (self.full_h // 2) * self.full_w
        self.nv12_bytes = self.y_bytes + self.uv_bytes
        self.downsample_ratio = float(downsample_ratio)
        self.white_despill = bool(white_despill)
        self.edge_tightness = float(edge_tightness)

        # Auto-detect FP16 vs FP32 ONNX checkpoint precision
        src_type = str(self._session.get_inputs()[0].type).lower()
        self.is_fp16 = "float16" in src_type
        self._np_dtype = np.float16 if self.is_fp16 else np.float32
        self._torch_dtype = torch.float16 if self.is_fp16 else torch.float32

        # Pinned host ring buffers for zero-copy FFmpeg pipe <-> CUDA DMA transfers
        self.ring_size = max(4, int(ring_size))
        self.pin_in_ring = [
            torch.empty(self.nv12_bytes, dtype=torch.uint8, pin_memory=True)
            for _ in range(self.ring_size)
        ]
        self.pin_out_ring = [
            torch.empty(self.nv12_bytes, dtype=torch.uint8, pin_memory=True)
            for _ in range(self.ring_size)
        ]
        self.pin_in_views = [memoryview(t.numpy()) for t in self.pin_in_ring]
        self.pin_out_views = [memoryview(t.numpy()) for t in self.pin_out_ring]

        # Pre-allocate GPU staging tensors for NV12 input/output and ORT fgr/pha outputs
        self._nv12_in_gpu = torch.empty(self.nv12_bytes, dtype=torch.uint8, device=self._device)
        self._nv12_out_gpu = torch.empty(self.nv12_bytes, dtype=torch.uint8, device=self._device)
        self._fgr_gpu = torch.empty(
            (1, 3, self.matte_h, self.matte_w), dtype=self._torch_dtype, device=self._device
        ).contiguous()
        self._pha_gpu = torch.empty(
            (1, 1, self.matte_h, self.matte_w), dtype=self._torch_dtype, device=self._device
        ).contiguous()

        # RVM always expects `downsample_ratio` as float32 on CPU (even for FP16 checkpoints!)
        self._dsr_ort = ort.OrtValue.ortvalue_from_numpy(
            np.array([self.downsample_ratio], dtype=np.float32), "cpu", 0
        )

        # Pre-convert & upload static background image ONCE to GPU VRAM as BT.709 NV12
        self._static_bg_y = None
        self._static_bg_uv = None
        if static_bg_pil is not None:
            bg_np = np.asarray(static_bg_pil, dtype=np.uint8)
            bg_rgb_gpu = torch.from_numpy(bg_np.copy()).to(self._device)
            self._static_bg_y, self._static_bg_uv = rgb_u8_to_bt709_nv12_tensors(bg_rgb_gpu)

        self._rec_ort: list = []
        self._warmed_up = False
        self.reset()

    def reset(self) -> None:
        zero = np.zeros((1, 1, 1, 1), dtype=self._np_dtype)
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
            element_type=self._np_dtype,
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
            element_type=self._np_dtype,
            shape=(1, 3, self.matte_h, self.matte_w),
            buffer_ptr=self._fgr_gpu.data_ptr(),
        )
        io.bind_output(
            name="pha",
            device_type="cuda",
            device_id=0,
            element_type=self._np_dtype,
            shape=(1, 1, self.matte_h, self.matte_w),
            buffer_ptr=self._pha_gpu.data_ptr(),
        )
        io.bind_output("r1o", "cuda", 0)
        io.bind_output("r2o", "cuda", 0)
        io.bind_output("r3o", "cuda", 0)
        io.bind_output("r4o", "cuda", 0)

        self._torch.cuda.current_stream().synchronize()
        self._session.run_with_iobinding(io)
        io.synchronize_outputs()
        outs = io.get_outputs()
        self._rec_ort = list(outs[2:6])

    def process_slot(
        self, in_slot: int, out_slot: int, dynamic_bg_pil: Optional[Image.Image] = None
    ) -> None:
        """Process pinned NV12 `in_slot` on GPU and write finished NV12 into pinned `out_slot`."""
        with self._torch.no_grad():
            self._nv12_in_gpu.copy_(self.pin_in_ring[in_slot], non_blocking=True)
            y_in = self._nv12_in_gpu[: self.y_bytes].view(self.full_h, self.full_w)
            uv_in = self._nv12_in_gpu[self.y_bytes :].view(self.full_h // 2, self.full_w // 2, 2)

            matte_in = nv12_to_rgb_nchw_bt709(
                y_in, uv_in, self.matte_h, self.matte_w, self._torch_dtype
            )

            if not self._warmed_up:
                for _ in range(self._warmup_passes):
                    self._run_ort_step(matte_in)
                self._warmed_up = True

            self._run_ort_step(matte_in)

            if self._static_bg_y is not None and self._static_bg_uv is not None:
                bg_y, bg_uv = self._static_bg_y, self._static_bg_uv
            else:
                assert dynamic_bg_pil is not None
                bg_np = np.asarray(dynamic_bg_pil, dtype=np.uint8)
                bg_rgb_gpu = self._torch.from_numpy(bg_np.copy()).to(self._device)
                bg_y, bg_uv = rgb_u8_to_bt709_nv12_tensors(bg_rgb_gpu)

            y_out, uv_out = torch_composite_nv12_frame(
                y_in_u8=y_in,
                uv_in_u8=uv_in,
                matte_in_nchw=matte_in,
                fgr_nchw=self._fgr_gpu,
                pha_nchw=self._pha_gpu,
                bg_y_u8=bg_y,
                bg_uv_u8=bg_uv,
                white_despill=self.white_despill,
                edge_tightness=self.edge_tightness,
            )

            self._nv12_out_gpu[: self.y_bytes].copy_(y_out.reshape(-1))
            self._nv12_out_gpu[self.y_bytes :].copy_(uv_out.reshape(-1))
            self.pin_out_ring[out_slot].copy_(self._nv12_out_gpu)
