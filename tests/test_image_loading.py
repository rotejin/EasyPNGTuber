"""画像の読み込みを見張るテスト（16bit の PNG・0 バイトや壊れたファイル・SimpleAligner のグレー画像）。

    uv run python -m unittest discover -s tests -v

- 16bit の PNG を 8bit に直さずに通していた。3 チャンネルの物はアルファが 65535 のうち 255 で
  ほぼ透明になり、位置合わせは OpenCV のエラーで全部失敗していた（警告なし）。
- 0 バイトのファイルで OpenCV が例外を出し、SimpleAligner は何も言わずに失敗していた。
- SimpleAligner で、グレーのベースにアルファ付きのカラーの差分を重ねると、プレビューが
  例外で止まっていた（アルファ無しの差分なら動いていた）。
- SimpleAligner のファイル選択で WebP を選べず、読めなかった時も何も言わなかった。

画面は出しません。設定（QSettings）は、一時フォルダの INI ファイルに差し替えます。
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import cv2_utils  # noqa: E402
from test_parts_mixer import SAMPLE, wait_until_processed  # noqa: E402
from test_saving import open_window  # noqa: E402
from test_simple_aligner_state import wait_for_alignment  # noqa: E402


def setUpModule():
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])


class Cv2UtilsLoadTest(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write16(self, name, pixel, channels):
        path = str(self.folder / name)
        cv2.imwrite(path, np.full((4, 6, channels), pixel, dtype=np.uint16))
        return path

    def test_16bit_color_png_becomes_8bit_and_opaque(self):
        path = self.write16("color16.png", (0, 257 * 100, 65535), 3)
        image = cv2_utils.load_image_as_bgra(path)
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(image.shape, (4, 6, 4))
        self.assertEqual(image[0, 0].tolist(), [0, 100, 255, 255])  # アルファは不透明（255）

    def test_16bit_png_with_alpha_keeps_its_alpha(self):
        path = self.write16("alpha16.png", (257 * 10, 257 * 20, 257 * 30, 257 * 128), 4)
        image = cv2_utils.load_image_as_bgra(path)
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(image[0, 0].tolist(), [10, 20, 30, 128])

    def test_load_image_also_reads_16bit_as_8bit(self):
        path = self.write16("color16.png", (257 * 7, 257 * 8, 257 * 9), 3)
        image = cv2_utils.load_image(path)
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(image[0, 0].tolist(), [7, 8, 9])

    def test_an_empty_file_is_unreadable_without_an_opencv_error(self):
        path = self.folder / "empty.png"
        path.write_bytes(b"")
        self.assertIsNone(cv2_utils.load_image(str(path)))
        with self.assertRaises(ValueError):
            cv2_utils.load_image_as_bgra(str(path))

    def test_a_broken_file_is_unreadable(self):
        path = self.folder / "broken.png"
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4)
        self.assertIsNone(cv2_utils.load_image(str(path)))
        with self.assertRaises(ValueError):
            cv2_utils.load_image_as_bgra(str(path))


class PartsMixer16BitTest(unittest.TestCase):
    """16bit にした表情シートでも、8bit の時と同じく位置合わせできる（前は 3 枚とも失敗）。"""

    def test_a_16bit_sheet_aligns_like_the_8bit_one(self):
        from PySide6.QtWidgets import QApplication

        import parts_mixer

        app = QApplication.instance()
        sheet = cv2_utils.load_image_as_bgra(str(SAMPLE))
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "sheet16.png")
            cv2.imwrite(path, sheet.astype(np.uint16) * 257)
            window = open_window(self, parts_mixer, "PartsMixerWindow")
            with mock.patch.object(parts_mixer.QMessageBox, "warning") as warning:
                window._load_image(path)
                warning.assert_not_called()
                window._execute_process()
                self.addCleanup(wait_until_processed, window, app)
                wait_until_processed(window, app)
                warning.assert_not_called()
        self.assertTrue(np.array_equal(window.source_image, sheet))
        self.assertEqual(len(window.items), 4)
        for item in window.items:
            self.assertEqual(item.aligned_image.dtype, np.uint8)
            self.assertTrue(item.alignment_success, f"画像{item.index + 1} の位置合わせが失敗した")


class SimpleAlignerImageTest(unittest.TestCase):

    def setUp(self):
        import simple_aligner_app

        self.module = simple_aligner_app
        self.window = open_window(self, simple_aligner_app, "SimpleAlignerWindow")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

        sheet = cv2_utils.load_image_as_bgra(str(SAMPLE))
        h, w = sheet.shape[0] // 2, sheet.shape[1] // 2
        self.gray_base = str(self.folder / "base_gray.png")
        cv2_utils.save_image(self.gray_base, cv2.cvtColor(sheet[:h, :w], cv2.COLOR_BGRA2GRAY))
        self.color_diff = str(self.folder / "diff_color.png")
        cv2_utils.save_image(self.color_diff, sheet[:h, w:w * 2])
        self.empty = self.folder / "empty.png"
        self.empty.write_bytes(b"")
        self.broken = self.folder / "broken.png"
        self.broken.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4)

    def open_base(self, path):
        with mock.patch.object(self.module.QFileDialog, "getOpenFileName", return_value=(str(path), "")) as dialog, \
                mock.patch.object(self.module.QMessageBox, "warning") as warning:
            self.window._load_base_image()
        return dialog, warning

    def add_images(self, paths):
        with mock.patch.object(self.module.QFileDialog, "getOpenFileNames",
                               return_value=([str(p) for p in paths], "")) as dialog, \
                mock.patch.object(self.module.QMessageBox, "warning") as warning:
            self.window._add_images()
        return dialog, warning

    def test_a_gray_base_with_a_color_difference_works(self):
        _, warning = self.open_base(self.gray_base)
        warning.assert_not_called()
        self.assertEqual(self.window.base_image.ndim, 3)  # カラーに直してある
        self.add_images([self.color_diff])
        self.window._on_image_selected(0)       # プレビューに重ねる（前は、ここで例外）
        self.window.current_index = 0
        with mock.patch.object(self.module.QMessageBox, "warning") as warning:
            self.window._align_current()
            wait_for_alignment(self.window)
        warning.assert_not_called()
        self.assertTrue(self.window.images[0].alignment_success)
        with tempfile.TemporaryDirectory() as out, \
                mock.patch.object(self.module.QFileDialog, "getExistingDirectory", return_value=out), \
                mock.patch.object(self.module.QMessageBox, "information"), \
                mock.patch.object(self.module.QMessageBox, "warning") as warning:
            self.window._save_all()
            warning.assert_not_called()
            self.assertEqual(sorted(os.listdir(out)), ["base_gray_00.png", "base_gray_01.png"])

    def test_a_square_gray_base_does_not_build_a_huge_array(self):
        square = str(self.folder / "square_gray.png")
        cv2_utils.save_image(square, np.full((64, 64), 128, np.uint8))
        self.open_base(square)
        self.window.preview.set_overlay_image(np.full((64, 64, 4), 200, np.uint8))  # 前は (64, 64, 64) を作って例外

    def test_the_file_dialogs_offer_webp(self):
        dialog, _ = self.open_base("")
        self.assertIn("*.webp", dialog.call_args.args[3])
        dialog, _ = self.add_images([])
        self.assertIn("*.webp", dialog.call_args.args[3])

    def test_an_unreadable_base_is_reported_and_the_old_base_is_kept(self):
        self.open_base(self.gray_base)
        base, label = self.window.base_image, self.window.lbl_base.text()
        _, warning = self.open_base(self.empty)
        warning.assert_called_once()
        self.assertIn("empty.png", warning.call_args.args[2])
        self.assertIs(self.window.base_image, base)
        self.assertEqual(self.window.lbl_base.text(), label)

    def test_unreadable_differences_are_reported_together(self):
        self.open_base(self.gray_base)
        _, warning = self.add_images([self.color_diff, self.empty, self.broken])
        warning.assert_called_once()
        message = warning.call_args.args[2]
        self.assertIn("empty.png", message)
        self.assertIn("broken.png", message)
        self.assertNotIn("diff_color.png", message)
        self.assertEqual(len(self.window.images), 1)

    def test_dropping_unreadable_files_is_reported_and_the_rest_are_added(self):
        from PySide6.QtCore import QMimeData, QUrl

        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(p)) for p in (self.gray_base, self.empty, self.color_diff)])
        event = mock.Mock()
        event.mimeData.return_value = mime
        with mock.patch.object(self.module.QMessageBox, "warning") as warning:
            self.window.dropEvent(event)
        warning.assert_called_once()
        self.assertIn("empty.png", warning.call_args.args[2])
        self.assertIsNotNone(self.window.base_image)
        self.assertEqual([item.name for item in self.window.images], ["diff_color.png"])


if __name__ == "__main__":
    unittest.main()
