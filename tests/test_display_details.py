"""表示の細かいずれを見張るテスト。

    uv run python -m unittest discover -s tests -v

- GridTiler の「出力サイズ」の表示が、実際に保存される大きさと 1px ずれることがあった。
- Parts Mixer で「フィット」のあと縮小を押すと、合わせた倍率より大きくなった（1.0 に戻していた）。
- 確認の窓のボタンなど、Qt の標準の文字が英語（Yes / No）だった。

画面は出しません。設定（QSettings）は、一時フォルダの INI ファイルに差し替えます。
"""
import inspect
import os
import re
import sys
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from test_parts_mixer import processed_window  # noqa: E402


def setUpModule():
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])


class GridTilerOutputSizeTest(unittest.TestCase):

    def test_the_shown_output_size_is_the_saved_size(self):
        import grid_tiler

        window = grid_tiler.GridTilerWindow()
        self.addCleanup(window.close)
        # 前にずれた 2 つ（1700x1000 の 2x2 は 2400x1411 と出て 2400x1410、1500x1000 の 3x3 は
        # 2400x1600 と出て 2400x1599）と、縮めない大きさ・縦長・とても横長の物
        for w, h, grid in ((1700, 1000, 2), (1500, 1000, 3), (1024, 1024, 2), (1365, 768, 2), (5000, 37, 3)):
            with self.subTest(size=(w, h, grid)):
                window.source_image = np.zeros((h, w, 4), np.uint8)
                window.combo_grid.setCurrentIndex(0 if grid == 2 else 1)
                window._update_output_info()
                shown = re.match(r"出力サイズ: (\d+) x (\d+)", window.lbl_output_size.text())
                self.assertIsNotNone(shown, window.lbl_output_size.text())
                tiled = window._create_tiled_image()
                self.assertEqual((int(shown.group(1)), int(shown.group(2))), (tiled.shape[1], tiled.shape[0]))
                self.assertEqual(tiled.shape[1] % grid, 0)  # 保存される物は、いつも分割数で割り切れる
                self.assertEqual(tiled.shape[0] % grid, 0)


class PartsMixerPreviewFitTest(unittest.TestCase):

    def test_zooming_out_after_fit_makes_the_previews_smaller(self):
        import parts_mixer

        window, _ = processed_window(self, parts_mixer, "PartsMixerWindow")
        window._do_update_previews()
        window._preview_fit()
        fitted = window.quad_preview.current_scale()
        self.assertIsNotNone(fitted)
        self.assertAlmostEqual(window.preview_zoom_level, fitted)
        self.assertEqual(window.lbl_preview_zoom.text(), f"{int(fitted * 100)}%")
        window._preview_zoom_out()
        self.assertLess(window.quad_preview.current_scale(), fitted, "縮小したのに大きくなった")
        window._preview_zoom_in()
        self.assertAlmostEqual(window.quad_preview.current_scale(), fitted)

    def test_zooming_out_below_25_percent_does_not_enlarge(self):
        # 大きな画像を小さな窓で合わせると、25% より小さくなる。前は縮小の下限が 25% だったので、
        # そこから縮小を押すと 25% まで大きくなった
        import parts_mixer

        window, _ = processed_window(self, parts_mixer, "PartsMixerWindow")
        window._do_update_previews()
        window.preview_zoom_level = 0.2
        window._apply_preview_zoom()
        window._preview_zoom_out()
        self.assertLess(window.quad_preview.current_scale(), 0.2)


class JapaneseQtTextsTest(unittest.TestCase):

    def test_standard_buttons_are_in_japanese(self):
        from PySide6.QtWidgets import QApplication, QMessageBox

        from qt_japanese import use_japanese_qt_texts

        app = QApplication.instance()
        translator = use_japanese_qt_texts(app)
        self.assertIsNotNone(translator, "Qt の日本語訳（qtbase_ja）が見つからない")
        self.addCleanup(app.removeTranslator, translator)  # ほかのテストに残さない
        box = QMessageBox(QMessageBox.Icon.Question, "確認", "続行しますか？",
                          QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        self.addCleanup(box.deleteLater)
        self.assertTrue(box.button(QMessageBox.StandardButton.Yes).text().startswith("はい"))
        self.assertTrue(box.button(QMessageBox.StandardButton.No).text().startswith("いいえ"))

    def test_every_tool_uses_the_japanese_texts(self):
        import grid_tiler
        import mask_composer
        import parts_mixer
        import simple_aligner_app

        for module in (parts_mixer, mask_composer, simple_aligner_app, grid_tiler):
            with self.subTest(tool=module.__name__):
                self.assertIn("use_japanese_qt_texts(app)", inspect.getsource(module.main))


if __name__ == "__main__":
    unittest.main()
