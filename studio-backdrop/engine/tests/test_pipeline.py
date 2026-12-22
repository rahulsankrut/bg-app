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


if __name__ == "__main__":
    unittest.main()
