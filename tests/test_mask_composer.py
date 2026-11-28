"""マスクが、何も言わずに消えないことを見張るテスト（Mask Composer・マスクのキャンバス）。

    uv run python -m unittest discover -s tests -v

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

import numpy as np  # noqa: E402

from test_parts_mixer import EYE_AREA, SAMPLE, stroke, wait_until_processed  # noqa: E402


class MaskCanvasKeepMaskTest(unittest.TestCase):
    """set_image(keep_mask=True) は、大きさが同じ時だけ、マスクと履歴を残す。"""

    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from mask_canvas import MaskCanvas

        self.canvas = MaskCanvas()
        self.canvas.set_image(np.zeros((100, 120, 4), np.uint8))
        stroke(self.canvas, (40, 60, 20, 80))
        self.mask = self.canvas.get_mask()
        assert self.mask.any()

    def test_without_keep_mask_the_mask_and_history_are_cleared(self):
        self.canvas.set_image(np.full((100, 120, 4), 50, np.uint8))
        self.assertFalse(self.canvas.has_mask())
        self.assertEqual(self.canvas._history, [])

    def test_keep_mask_keeps_the_mask_and_history_for_the_same_size(self):
        image = np.full((100, 120, 4), 50, np.uint8)
        self.canvas.set_image(image, keep_mask=True)
        self.assertTrue(np.array_equal(self.canvas.mask, self.mask))
        self.assertEqual(len(self.canvas._history), 1)
        self.assertTrue(np.array_equal(self.canvas.base_image, image))

    def test_keep_mask_still_clears_for_a_different_size(self):
        self.canvas.set_image(np.zeros((90, 120, 4), np.uint8), keep_mask=True)
        self.assertEqual(self.canvas.mask.shape, (90, 120))
        self.assertFalse(self.canvas.has_mask())
        self.assertEqual(self.canvas._history, [])


class MaskComposerRerunTest(unittest.TestCase):
    """処理済みの結果にマスクを描いたあと「分割＆位置合わせ」をやり直す時は、先に確かめる。"""

    @classmethod
    def setUpClass(cls):
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        import mask_composer

        cls.mask_composer = mask_composer
        cls.settings_folder = tempfile.TemporaryDirectory()
        cls.app = QApplication.instance() or QApplication([])

        def temporary_settings(organization, application):
            path = os.path.join(cls.settings_folder.name, organization + "-" + application + ".ini")
            return QSettings(path, QSettings.Format.IniFormat)

        cls.patch = mock.patch.object(mask_composer, "QSettings", temporary_settings)
        cls.patch.start()

        cls.window = mask_composer.MaskComposerWindow()
        assert cls.window.settings.format() == QSettings.Format.IniFormat
        cls.window._load_image(str(SAMPLE))
        cls.window._execute_process()
        wait_until_processed(cls.window, cls.app)
        assert cls.window.items, "位置合わせが終わりませんでした"

    @classmethod
    def tearDownClass(cls):
        wait_until_processed(cls.window, cls.app)
        cls.window.close()
        cls.app.processEvents()
        cls.patch.stop()
        cls.settings_folder.cleanup()

    def setUp(self):
        self.window.mask_canvas.clear_mask()
        stroke(self.window.mask_canvas, EYE_AREA)
        self.mask = self.window.mask_canvas.get_mask()
        assert self.mask.any(), "マスクを描けませんでした"

    def tearDown(self):
        # 処理を始めたテスト（失敗した時も）のあとは、終わるまで待つ。
        # 待たずに次の処理を始めると、動いているスレッドが壊されて、テストごと落ちる。
        wait_until_processed(self.window, self.app)

    def test_rerun_asks_first_and_keeps_the_mask_when_declined(self):
        composer = self.mask_composer
        worker, items = self.window.worker, self.window.items
        with mock.patch.object(composer.QMessageBox, "question", return_value=composer.QMessageBox.StandardButton.No) as question:
            self.window._execute_process()
        question.assert_called_once()
        self.assertIn("マスク", question.call_args.args[2])
        self.assertIs(self.window.worker, worker)  # 処理は始まっていない
        self.assertIs(self.window.items, items)
        self.assertTrue(np.array_equal(self.window.mask_canvas.mask, self.mask))

    def test_rerun_clears_the_mask_when_accepted(self):
        composer = self.mask_composer
        worker = self.window.worker
        with mock.patch.object(composer.QMessageBox, "question", return_value=composer.QMessageBox.StandardButton.Yes) as question:
            self.window._execute_process()
        question.assert_called_once()
        self.assertIsNot(self.window.worker, worker)
        wait_until_processed(self.window, self.app)
        self.assertEqual(len(self.window.items), 4)
        self.assertFalse(self.window.mask_canvas.has_mask())

    def test_rerun_without_a_mask_does_not_ask(self):
        self.window.mask_canvas.clear_mask()
        composer = self.mask_composer
        with mock.patch.object(composer.QMessageBox, "question") as question:
            self.window._execute_process()
        question.assert_not_called()
        wait_until_processed(self.window, self.app)
        self.assertEqual(len(self.window.items), 4)


if __name__ == "__main__":
    unittest.main()
