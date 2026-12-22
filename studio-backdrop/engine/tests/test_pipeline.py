"""Automated unit & integration tests for Studio Backdrop."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from studio_backdrop.ffmpeg_utils import find_ffmpeg, probe_video
from studio_backdrop.gdrive import (
    extract_gdrive_file_id,
    is_gdrive_url,
    parse_confirm_form_url,
    sanitize_drive_filename,
)
from studio_backdrop.matte import composite_frame
from studio_backdrop.pipeline import RenderOptions, generate_preview, render_batch
from studio_backdrop.presets import load_presets, resolve_background


class TestPresetsAndCompositing(unittest.TestCase):
    def test_bundled_presets_exist(self) -> None:
        presets = load_presets()
        self.assertEqual(len(presets), 9)
        ids = {p.id for p in presets}
        self.assertIn("executive-walnut-office", ids)
        self.assertIn("sunlit-home-shelves", ids)
        self.assertIn("modern-glass-office", ids)
        for p in presets:
            self.assertTrue(p.path.is_file(), f"Missing preset file: {p.path}")

    def test_preset_resolution_variants(self) -> None:
        r1 = resolve_background("executive-walnut-office")
        r2 = resolve_background("EXECUTIVE_WALNUT_OFFICE")
        r3 = resolve_background("cozy-bookshelf-bokeh")  # legacy alias still works
        self.assertEqual(r1.path, r2.path)
        self.assertEqual(r1.path, r3.path)
        self.assertFalse(r1.is_video)
        with self.assertRaises(ValueError):
            resolve_background("nonexistent-preset-xyz")

    def test_composite_preserves_solid_interior_pixels_byte_for_byte(self) -> None:
        h, w = 32, 32
        src = np.full((h, w, 3), [123, 87, 45], dtype=np.uint8)
        # Deliberately different RVM fgr prediction to verify solid interior ignores it
        fgr = np.full((h, w, 3), [0.1, 0.2, 0.9], dtype=np.float32)
        bg = np.full((h, w, 3), [0.95, 0.95, 0.95], dtype=np.float32)
        pha = np.zeros((h, w, 1), dtype=np.float32)
        pha[8:24, 8:24, 0] = 0.99  # Solid person interior

        out = composite_frame(src, fgr, pha, bg, white_despill=True)
        # Interior must be exact untouched original camera pixels
        np.testing.assert_array_equal(out[10:22, 10:22], src[10:22, 10:22])
        # Pure background must be exact background color
        expected_bg = np.rint(bg[0, 0] * 255).astype(np.uint8)
        np.testing.assert_array_equal(out[0, 0], expected_bg)

    def test_decoupled_2x_matte_preserves_full_res_interior_pixels(self) -> None:
        # Simulates 4K full-res frame composited with a 2x-downscaled 1080p matte
        full_h, full_w = 64, 64
        mh, mw = 32, 32
        rng = np.random.default_rng(42)
        src = rng.integers(20, 220, size=(full_h, full_w, 3), dtype=np.uint8)
        fgr = np.full((mh, mw, 3), [0.1, 0.2, 0.9], dtype=np.float32)
        bg = np.full((full_h, full_w, 3), [240, 230, 210], dtype=np.uint8)
        pha = np.zeros((mh, mw, 1), dtype=np.float32)
        pha[8:24, 8:24, 0] = 0.99  # Solid interior in matte space -> [16:48, 16:48] full-res

        out = composite_frame(src, fgr, pha, bg, white_despill=True)
        self.assertEqual(out.shape, (full_h, full_w, 3))
        # Well inside solid interior (away from 2px bilinear transition): bit-exact original 4K pixels
        np.testing.assert_array_equal(out[20:44, 20:44], src[20:44, 20:44])
        # Far in background: exact bg pixels
        np.testing.assert_array_equal(out[0:10, 0:10], bg[0:10, 0:10])


class TestEndToEndBatchAndAudioIntegrity(unittest.TestCase):
    def test_batch_render_and_lossless_audio_copy(self) -> None:
        ffmpeg_bin = find_ffmpeg()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_dir = tmp_dir / "raw"
            out_dir = tmp_dir / "processed"
            raw_dir.mkdir()

            # Build two tiny 1-second 640x360 white-wall clips with real AAC audio
            clip1 = raw_dir / "take_01.mp4"
            clip2 = raw_dir / "take_02.mp4"
            for clip, freq in ((clip1, 440), (clip2, 523)):
                cmd = [
                    ffmpeg_bin, "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=white:s=640x360:r=24:d=0.5",
                    "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=48000:duration=0.5",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k",
                    "-shortest",
                    str(clip),
                ]
                subprocess.run(cmd, check=True)

            # 1. Batch render both clips
            opts = RenderOptions(
                background="executive-walnut-office",
                speed="fast",
                quiet=True,
                skip_existing=True,
            )
            summary1 = render_batch([raw_dir], out_dir, opts)
            self.assertEqual(summary1["total"], 2)
            self.assertEqual(summary1["rendered"], 2)
            self.assertEqual(summary1["errors"], 0)
            self.assertTrue((out_dir / "batch_report.json").is_file())
            progress_file = out_dir / ".studio_backdrop_progress.json"
            self.assertTrue(progress_file.is_file())
            prog = json.loads(progress_file.read_text(encoding="utf-8"))
            self.assertEqual(prog["status"], "completed")
            self.assertEqual(prog["percent"], 100.0)

            out1 = out_dir / "take_01_executive-walnut-office.mp4"
            self.assertTrue(out1.is_file())
            out_info = probe_video(out1)
            self.assertTrue(out_info.has_audio)
            self.assertEqual(out_info.audio_codec, "aac")

            # Verify audio stream is byte-for-byte identical via FFmpeg streamhash
            def audio_stream_hash(path: Path) -> str:
                res = subprocess.run(
                    [
                        ffmpeg_bin, "-v", "error",
                        "-i", str(path),
                        "-map", "0:a:0",
                        "-c:a", "copy",
                        "-f", "streamhash", "-",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                return res.stdout.strip()

            self.assertEqual(audio_stream_hash(clip1), audio_stream_hash(out1))

            # 2. Re-running batch skips already-finished outputs cleanly
            summary2 = render_batch([raw_dir], out_dir, opts)
            self.assertEqual(summary2["rendered"], 0)
            self.assertEqual(summary2["skipped"], 2)
            self.assertEqual(summary2["errors"], 0)

            # 3. Preview all-presets contact sheet
            preview_path = tmp_dir / "sheet.jpg"
            prev = generate_preview(raw_dir, preview_path, all_presets=True, options=opts)
            self.assertTrue(Path(prev["output_path"]).is_file())
            self.assertEqual(len(prev["presets_rendered"]), 9)


class TestGoogleDriveHelpers(unittest.TestCase):
    def test_extract_file_ids_across_url_variants(self) -> None:
        fid = "1AbCdEfGhIjKlMnOpQrStUvWxYz012345"
        self.assertTrue(is_gdrive_url(f"https://drive.google.com/file/d/{fid}/view?usp=sharing"))
        self.assertEqual(extract_gdrive_file_id(f"https://drive.google.com/file/d/{fid}/view?usp=drive_link"), fid)
        self.assertEqual(extract_gdrive_file_id(f"https://drive.google.com/open?id={fid}"), fid)
        self.assertEqual(extract_gdrive_file_id(f"https://drive.usercontent.google.com/download?id={fid}&export=download"), fid)
        self.assertEqual(extract_gdrive_file_id(fid), fid)
        with self.assertRaises(ValueError):
            extract_gdrive_file_id("https://example.com/not-drive")

    def test_parse_large_file_virus_scan_confirm_form(self) -> None:
        fid = "1AbCdEfGhIjKlMnOpQrStUvWxYz012345"
        sample_html = f'''
        <html><body>
        <form id="download-form" action="https://drive.usercontent.google.com/download" method="get">
          <input type="hidden" name="id" value="{fid}">
          <input type="hidden" name="export" value="download">
          <input type="hidden" name="confirm" value="t">
          <input type="hidden" name="uuid" value="abc-123-uuid">
        </form>
        </body></html>
        '''
        url = parse_confirm_form_url(sample_html, fid)
        self.assertIsNotNone(url)
        assert url is not None
        self.assertIn("https://drive.usercontent.google.com/download?", url)
        self.assertIn(f"id={fid}", url)
        self.assertIn("uuid=abc-123-uuid", url)
        self.assertIn("confirm=t", url)

    def test_sanitize_drive_filename(self) -> None:
        self.assertEqual(sanitize_drive_filename("Stockmarket 2 (4K).mov", "abc123456789"), "Stockmarket_2_4K_.mov")
        self.assertEqual(sanitize_drive_filename("raw_clip", "abc123456789"), "raw_clip.mp4")


class TestWebUIBackendAndEdgeCases(unittest.TestCase):
    def test_heic_conversion_on_macos(self) -> None:
        import platform
        import shutil
        from PIL import Image
        from studio_backdrop.presets import ensure_readable_image_path, prepare_static_background_pil

        if platform.system() != "Darwin" or not shutil.which("sips"):
            self.skipTest("macOS sips required for HEIC conversion test")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_jpg = tmp_dir / "sample.jpg"
            src_heic = tmp_dir / "iphone_room.heic"
            Image.new("RGB", (64, 64), (180, 140, 110)).save(src_jpg, format="JPEG")
            res = subprocess.run(
                ["sips", "-s", "format", "heic", str(src_jpg), "--out", str(src_heic)],
                capture_output=True,
                check=False,
            )
            if res.returncode != 0 or not src_heic.is_file():
                self.skipTest("sips could not generate HEIC test fixture")

            converted = ensure_readable_image_path(src_heic)
            self.assertEqual(converted.suffix.lower(), ".jpg")
            self.assertTrue(converted.is_file())
            img = prepare_static_background_pil(src_heic, 128, 72)
            self.assertEqual(img.size, (128, 72))

    def test_ui_upload_validation_dedup_and_job_reattach(self) -> None:
        import importlib.util
        import sys
        import threading
        import time
        import urllib.error
        import urllib.request
        from http.server import ThreadingHTTPServer

        repo_root = Path(__file__).resolve().parents[3]
        spec = importlib.util.spec_from_file_location("studio_ui_mod", repo_root / "ui.py")
        assert spec and spec.loader
        ui_mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = ui_mod
        spec.loader.exec_module(ui_mod)

        state = ui_mod.AppState()
        server = ThreadingHTTPServer(("127.0.0.1", 0), ui_mod.make_handler(state))
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        base = f"http://127.0.0.1:{port}"

        try:
            # 1. /api/status returns v1.3.0 and 9 presets
            with opener.open(f"{base}/api/status", timeout=5) as resp:
                st = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(st["version"], "1.3.0")
            self.assertEqual(len(st["presets"]), 9)
            self.assertIsNone(st["active_job_id"])

            # 2. Unsupported video upload returns HTTP 400 and deletes rejected file
            before_uploads = set(ui_mod.UPLOADS_DIR.iterdir())
            bad_req = urllib.request.Request(
                f"{base}/api/upload-video",
                data=b"not a video",
                headers={"X-Filename": "notes.txt"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                opener.open(bad_req, timeout=5)
            self.assertEqual(ctx.exception.code, 400)
            after_uploads = set(ui_mod.UPLOADS_DIR.iterdir())
            self.assertEqual(before_uploads, after_uploads)

            # 3. Duplicate basenames across two folders get unique output paths & concurrent 409 guard
            ffmpeg_bin = find_ffmpeg()
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                d1, d2, out_dir = tmp_dir / "a", tmp_dir / "b", tmp_dir / "out"
                d1.mkdir()
                d2.mkdir()
                v1, v2 = d1 / "clip.mp4", d2 / "clip.mp4"
                for v in (v1, v2):
                    subprocess.run(
                        [
                            ffmpeg_bin, "-y", "-v", "error",
                            "-f", "lavfi", "-i", "color=c=white:s=320x180:r=12:d=0.25",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            str(v),
                        ],
                        check=True,
                    )

                # Start batch job via POST /api/jobs
                payload = json.dumps(
                    {
                        "videos": [str(v1), str(v2)],
                        "backend": "local",
                        "background": "executive-walnut-office",
                        "speed": "fast",
                        "output_mode": "custom",
                        "output_dir": str(out_dir),
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"{base}/api/jobs",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 201)
                    job = json.loads(resp.read().decode("utf-8"))

                out_paths = [it["output_path"] for it in job["items"]]
                self.assertEqual(len(set(out_paths)), 2, f"Expected unique outputs, got {out_paths}")
                self.assertTrue(out_paths[0].endswith("clip_executive-walnut-office.mp4"))
                self.assertTrue(out_paths[1].endswith("clip_executive-walnut-office_2.mp4"))

                # Immediate second POST /api/jobs while active returns 409 Conflict
                req2 = urllib.request.Request(
                    f"{base}/api/jobs",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    opener.open(req2, timeout=5)
                except urllib.error.HTTPError as exc:
                    self.assertEqual(exc.code, 409)
                    err_body = json.loads(exc.read().decode("utf-8"))
                    self.assertEqual(err_body["active_job_id"], job["id"])

                # Poll GET /api/jobs until completed
                final_job = None
                for _ in range(90):
                    with opener.open(f"{base}/api/jobs", timeout=5) as resp:
                        listing = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(len(listing["jobs"]) >= 1)
                    cur = listing["jobs"][0]
                    if cur["status"] in ("completed", "error", "cancelled"):
                        final_job = cur
                        break
                    time.sleep(0.25)

                self.assertIsNotNone(final_job)
                assert final_job is not None
                self.assertEqual(final_job["status"], "completed", msg=final_job.get("logs"))
                self.assertEqual(final_job["total_cost_usd"], 0.0)
                for p in out_paths:
                    self.assertTrue(Path(p).is_file(), f"Missing rendered output: {p}")

            # 4. Modal billing endpoint, allowance update, and cost ledger tracking
            with tempfile.TemporaryDirectory() as btmp:
                orig_billing_file = ui_mod.BILLING_STATE_FILE
                ui_mod.BILLING_STATE_FILE = Path(btmp) / "billing_state.json"
                try:
                    state.record_modal_spend(0.015, 54.3)
                    state.record_modal_spend(0.025, 90.5)
                    cfg_req = urllib.request.Request(
                        f"{base}/api/modal/billing/config",
                        data=json.dumps({"monthly_credit_limit_usd": 100.0}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with opener.open(cfg_req, timeout=5) as resp:
                        binfo = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(binfo["monthly_credit_limit_usd"], 100.0)
                    self.assertAlmostEqual(binfo["local_tracked_spend_usd"], 0.04, places=4)
                    self.assertEqual(binfo["local_tracked_renders"], 2)
                    self.assertGreater(binfo["rate_per_min_usd"], 0.01)

                    # Verify COST_JSON & parallel chunk progress regexes
                    m = ui_mod.MODAL_COST_JSON_RE.search(
                        '[modal] COST_JSON {"gpu": "4x T4", "gpu_seconds": 120.4, "estimated_usd": 0.0265}'
                    )
                    self.assertIsNotNone(m)
                    assert m is not None
                    parsed = json.loads(m.group(1))
                    self.assertEqual(parsed["gpu"], "4x T4")
                    self.assertAlmostEqual(parsed["gpu_seconds"], 120.4, places=2)
                    self.assertAlmostEqual(parsed["estimated_usd"], 0.0265, places=5)

                    pm = ui_mod.PARALLEL_CHUNKS_RE.search("[modal] PARALLEL_CHUNKS 4")
                    self.assertIsNotNone(pm)
                    assert pm is not None
                    self.assertEqual(int(pm.group(1)), 4)

                    p_single = ui_mod.PROGRESS_RE.search(
                        "[studio-backdrop] seg_002.mp4:  48.5% (2260/4666 frames, 52.3 fps, ETA 46s)"
                    )
                    self.assertIsNotNone(p_single)
                    assert p_single is not None
                    self.assertEqual(p_single.group(1), "seg_002.mp4")
                    self.assertAlmostEqual(float(p_single.group(2)), 48.5, places=1)
                    self.assertAlmostEqual(float(p_single.group(5)), 52.3, places=1)
                    self.assertEqual(int(p_single.group(6)), 46)
                finally:
                    ui_mod.BILLING_STATE_FILE = orig_billing_file
        finally:
            server.shutdown()
            server.server_close()

    def test_gpu_compositor_disabled_without_cuda_and_chunk_concat_audio_lossless(self) -> None:
        from studio_backdrop.gpu_pipeline import is_gpu_compositor_available

        # On macOS / CPU environments without STUDIO_BACKDROP_CUDA=1, must stay cleanly disabled
        self.assertFalse(is_gpu_compositor_available())

        # Verify keyframe segment split -> chunk render with force_fps -> lossless concat + audio copy
        ffmpeg_bin = find_ffmpeg()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "long_test.mp4"
            subprocess.run(
                [
                    ffmpeg_bin, "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=white:s=320x180:r=24:d=2.0",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2.0",
                    "-g", "24", "-keyint_min", "24", "-sc_threshold", "0",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k",
                    "-shortest",
                    str(src),
                ],
                check=True,
            )

            chunks_dir = tmp_dir / "chunks"
            chunks_dir.mkdir()
            subprocess.run(
                [
                    ffmpeg_bin, "-y", "-v", "error",
                    "-i", str(src),
                    "-map", "0:v:0", "-c:v", "copy", "-an",
                    "-f", "segment", "-segment_time", "1", "-reset_timestamps", "1",
                    str(chunks_dir / "seg_%03d.mp4"),
                ],
                check=True,
            )
            segs = sorted(chunks_dir.glob("seg_*.mp4"))
            self.assertGreaterEqual(len(segs), 2)

            src_info = probe_video(src)
            out_segs = []
            for idx, seg in enumerate(segs):
                out_seg = chunks_dir / f"out_{idx:03d}.mp4"
                opts = RenderOptions(
                    background="executive-walnut-office",
                    speed="fast",
                    force_fps=src_info.fps_str,
                    quiet=True,
                    skip_existing=False,
                )
                summary = render_batch([seg], out_seg, opts)
                self.assertEqual(summary["errors"], 0)
                self.assertTrue(out_seg.is_file())
                out_segs.append(out_seg)

            concat_txt = chunks_dir / "concat.txt"
            concat_txt.write_text(
                "\n".join(f"file '{p.resolve()}'" for p in out_segs) + "\n",
                encoding="utf-8",
            )
            stitched = tmp_dir / "stitched.mp4"
            subprocess.run(
                [
                    ffmpeg_bin, "-y", "-v", "error",
                    "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                    "-i", str(src),
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "copy",
                    "-movflags", "+faststart",
                    str(stitched),
                ],
                check=True,
            )
            stitched_info = probe_video(stitched)
            self.assertEqual((stitched_info.width, stitched_info.height), (320, 180))
            self.assertTrue(stitched_info.has_audio)
            self.assertGreater(stitched_info.duration, 1.8)

            def audio_hash(p: Path) -> str:
                return subprocess.run(
                    [ffmpeg_bin, "-v", "error", "-i", str(p), "-map", "0:a:0", "-c:a", "copy", "-f", "streamhash", "-"],
                    capture_output=True, text=True, check=True,
                ).stdout.strip()

            self.assertEqual(audio_hash(src), audio_hash(stitched))


if __name__ == "__main__":
    unittest.main()
