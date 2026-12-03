"""表示の細かいずれを見張るテスト。

    uv run python -m unittest discover -s tests -v

- GridTiler の「出力サイズ」の表示が、実際に保存される大きさと 1px ずれることがあった。
- Parts Mixer で「フィット」のあと縮小を押すと、合わせた倍率より大きくなった（1.0 に戻していた）。
  Mask Composer のプレビュー（下限 25%）と SimpleAligner（合わせると 1% まで、縮小は 10% まで）も同じだった。
- 確認の窓のボタンなど、Qt の標準の文字が英語（Yes / No）だった。
- プレビューがアルファを捨てていたので、透明な所が、そこに残っている色（ふつうは黒）で見え、
  半透明の輪郭も不透明に見えていた。
- 細い画像（幅や高さが数 px）を縮めて見せると、大きさが 0 になって cv2.resize が例外を出し、
  表示が止まった。Parts Mixer・Mask Composer では、読み込みのサムネイルでも止まった。

画面は出しません。設定（QSettings）は、一時フォルダの INI ファイルに差し替えます。
"""
import importlib
import inspect
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import cv2_utils  # noqa: E402
from test_parts_mixer import processed_window  # noqa: E402
from test_saving import open_window  # noqa: E402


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


class OtherZoomOutTest(unittest.TestCase):
    """Parts Mixer と同じく、合わせた倍率より小さい所から縮小を押しても、大きくならない。"""

    def test_mask_composer_preview_below_25_percent(self):
        import mask_composer

        window = open_window(self, mask_composer, "MaskComposerWindow")
        window.preview_zoom_level = 0.2  # 大きな画像を「ウィンドウに合わせる」と、25% を切る
        window._apply_preview_zoom()
        window._preview_zoom_out()
        self.assertLess(window.preview_base.scale, 0.2, "縮小したのに大きくなった")

    def test_simple_aligner_below_10_percent(self):
        import simple_aligner_app

        window = open_window(self, simple_aligner_app, "SimpleAlignerWindow")
        window.preview.set_base_image(np.zeros((100, 100, 3), np.uint8))
        window.preview.scale = 0.05  # 大きな画像を小さな窓で合わせた時の倍率
        window._zoom_out()
        self.assertLess(window.preview.scale, 0.05, "縮小したのに大きくなった")
        self.assertEqual(window.lbl_zoom.text(), f"{int(window.preview.scale * 100)}%")

    def test_simple_aligner_fit_and_zoom_out_share_the_lower_limit(self):
        import simple_aligner_app

        window = open_window(self, simple_aligner_app, "SimpleAlignerWindow")
        window.preview.set_base_image(np.zeros((20000, 2, 3), np.uint8))  # 縦にとても長い（合わせると 10% を切る）
        window._zoom_fit()
        fitted = window.preview.scale
        self.assertLess(fitted, 0.1)
        window._zoom_out()
        self.assertLessEqual(window.preview.scale, fitted, "縮小したのに大きくなった")


class TransparencyPreviewTest(unittest.TestCase):
    """プレビューでは、透明な所をチェッカーボードの上に見せる（保存する画像は変えない）。"""

    # チェッカーボード（cv2_utils.create_checkerboard の初期値）: 20px ごとに (200,200,200) と白
    LIGHT_GRAY, WHITE = (200, 200, 200), (255, 255, 255)

    def picture(self):
        """左から 40px ずつ、透明（色は赤のまま残っている）・半透明の赤・不透明の赤。"""
        image = np.zeros((40, 120, 4), np.uint8)
        image[:, :, 2] = 255
        image[:, 40:80, 3] = 128
        image[:, 80:, 3] = 255
        return image

    def shown(self, label, x, y):
        color = label.pixmap().toImage().pixelColor(x, y)
        return (color.blue(), color.green(), color.red())

    def check(self, set_image, label):
        picture = self.picture()
        original = picture.copy()
        set_image(picture)
        self.assertEqual(self.shown(label, 5, 5), self.LIGHT_GRAY, "透明な所が、残っている色で見えた")
        self.assertEqual(self.shown(label, 25, 5), self.WHITE)
        self.assertEqual(self.shown(label, 100, 5), (0, 0, 255))
        b, g, r = self.shown(label, 45, 5)  # 半透明の赤（α=128）を、薄いグレーの上に重ねた色
        self.assertAlmostEqual(b, 100, delta=1)
        self.assertAlmostEqual(g, 100, delta=1)
        self.assertAlmostEqual(r, 228, delta=1)
        self.assertTrue(np.array_equal(picture, original), "見せるために、画像を書き換えた")

    def test_preview_widget(self):
        from preview_widget import PreviewWidget

        widget = PreviewWidget()
        self.addCleanup(widget.deleteLater)
        self.check(widget.set_base_image, widget.label)

    def test_simple_aligner_preview(self):
        from simple_aligner_app import SimplePreviewWidget

        widget = SimplePreviewWidget()
        self.addCleanup(widget.deleteLater)
        self.check(widget.set_base_image, widget.label)

    def test_simple_aligner_overlay_weight_is_half_of_its_alpha(self):
        # SimpleAligner は差分を、そのアルファの半分の重みでベースに重ねて見せる。前は numpy の float で
        # 計算して切り捨てていた（大きな画像では 1 回 0.2 秒ほど窓が止まり、色は 1 段まで暗かった）。
        # 今は OpenCV の blendLinear で、正確な値の四捨五入（0.5 段まで）
        from simple_aligner_app import SimplePreviewWidget

        widget = SimplePreviewWidget()
        self.addCleanup(widget.deleteLater)
        widget.set_base_image(np.full((40, 120, 3), 100, np.uint8))  # 不透明なグレー
        widget.set_overlay_image(self.picture())  # 左から 透明・半透明（α=128）・不透明の赤
        for x, alpha in ((5, 0), (45, 128), (100, 255)):
            weight = alpha / 255 * 0.5
            exact = (100 * (1 - weight), 100 * (1 - weight), 100 * (1 - weight) + 255 * weight)
            for shown, expected in zip(self.shown(widget.label, x, 5), exact):
                self.assertAlmostEqual(shown, expected, delta=0.51, msg=f"α={alpha}")

    def test_images_without_alpha_are_shown_as_they_are(self):
        picture = np.random.default_rng(0).integers(0, 256, (30, 40, 3), dtype=np.uint8)
        self.assertTrue(np.array_equal(cv2_utils.composite_on_checkerboard(picture), picture))
        opaque = np.dstack([picture, np.full((30, 40), 255, np.uint8)])
        self.assertTrue(np.array_equal(cv2_utils.composite_on_checkerboard(opaque), picture))

    def test_compositing_is_within_about_one_level_of_the_exact_color(self):
        # 8bit の整数のまま「色×α」と「チェッカーボード×(1-α)」を別々に丸めて足すので、差は 1 段ほどまで
        # （OpenCV の mRGBA 変換は、端の画素だけ (x+128)/255 で丸めるので、片方が 0.502 段ずれることがある）
        picture = np.random.default_rng(1).integers(0, 256, (70, 90, 4), dtype=np.uint8)
        shown = cv2_utils.composite_on_checkerboard(picture)
        weight = picture[:, :, 3:4] / 255.0
        exact = picture[:, :, :3] * weight + cv2_utils.create_checkerboard((70, 90)) * (1 - weight)
        self.assertLess(float(np.abs(shown - exact).max()), 1.01)

    def test_the_checkerboard_is_the_same_as_before(self):
        def before(size, checker_size, color1=(200, 200, 200), color2=(255, 255, 255)):
            # 前の作り方（1 マスずつ塗る）
            h, w = size
            result = np.zeros((h, w, 3), dtype=np.uint8)
            for y in range(0, h, checker_size):
                for x in range(0, w, checker_size):
                    color = color1 if ((x // checker_size) + (y // checker_size)) % 2 == 0 else color2
                    result[y:y + checker_size, x:x + checker_size] = color
            return result

        for size in ((1, 1), (1, 300), (300, 1), (37, 41), (40, 40), (59, 61), (0, 5)):
            for checker_size in (1, 7, 20):
                with self.subTest(size=size, checker_size=checker_size):
                    board = cv2_utils.create_checkerboard(size, checker_size)
                    self.assertTrue(np.array_equal(board, before(size, checker_size)))
                    self.assertTrue(board.flags.c_contiguous)
        self.assertTrue(np.array_equal(cv2_utils.create_checkerboard((45, 50), 20, (1, 2, 3), (4, 5, 6)),
                                       before((45, 50), 20, (1, 2, 3), (4, 5, 6))))

    def test_the_composite_is_made_once_per_base_image(self):
        # 倍率を変える・範囲をドラッグする等のたびに重ね直すと、大きな透明の画像で重くなる
        from unittest import mock

        import preview_widget
        import simple_aligner_app

        blue = self.picture()
        blue[:, :, :3] = (255, 0, 0)
        for module, widget_class in ((preview_widget, "PreviewWidget"), (simple_aligner_app, "SimplePreviewWidget")):
            with self.subTest(widget=widget_class), \
                    mock.patch.object(module, "composite_on_checkerboard",
                                      wraps=cv2_utils.composite_on_checkerboard) as composite:
                widget = getattr(module, widget_class)()
                self.addCleanup(widget.deleteLater)
                widget.set_base_image(self.picture())
                widget.set_roi(10, 5, 30, 20)
                widget.clear_roi()
                widget.fit_to_window()
                self.assertEqual(composite.call_count, 1)
                widget.set_base_image(blue)  # 新しいベース画像は、重ね直す
                self.assertEqual(composite.call_count, 2)
                widget.scale = 1.0
                widget.set_roi(0, 30, 1, 1)
                self.assertEqual(self.shown(widget.label, 100, 5), (255, 0, 0), "前のベース画像のまま見えた")

    def test_overlays_and_masks_are_drawn_over_the_kept_composite(self):
        # 取っておく重ねた物は書き換えられないので、上に描く時は、どれもコピーに描くこと
        from preview_widget import PreviewWidget
        from simple_aligner_app import SimplePreviewWidget

        overlay = self.picture()[:, ::-1].copy()
        mask = np.zeros((40, 120), np.uint8)
        mask[10:30, 20:100] = 255
        widget = PreviewWidget()
        self.addCleanup(widget.deleteLater)
        widget.set_base_image(self.picture())
        widget.set_overlay_image(overlay)
        widget.set_show_mask(True)
        widget.set_mask(mask)
        widget.set_roi(10, 5, 30, 20)
        widget.set_overlay_image(overlay[:, :, :3].copy())  # アルファの無いオーバーレイ
        self.assertFalse(widget.label.pixmap().isNull())
        simple = SimplePreviewWidget()
        self.addCleanup(simple.deleteLater)
        simple.set_base_image(self.picture())
        simple.set_overlay_image(overlay)
        simple.set_roi(10, 5, 30, 20)
        simple.set_overlay_image(overlay[:, :, :3].copy())
        self.assertFalse(simple.label.pixmap().isNull())


class ThinImageDisplayTest(unittest.TestCase):
    """細い画像を縮めて見せても、止まらない（見せる大きさは、縦横とも 1px 以上）。"""

    SHAPES = ((1, 300), (300, 1), (1, 1), (2, 600))

    def assert_shown(self, label):
        pixmap = label.pixmap()
        self.assertFalse(pixmap.isNull())
        self.assertGreaterEqual(min(pixmap.width(), pixmap.height()), 1)

    def test_preview_widget(self):
        from preview_widget import PreviewWidget

        for height, width in self.SHAPES:
            with self.subTest(size=(width, height)):
                widget = PreviewWidget()
                self.addCleanup(widget.deleteLater)
                widget.set_base_image(np.full((height, width, 4), 255, np.uint8))
                widget.set_scale(0.1)  # 下限まで縮める
                widget.fit_to_window()
                widget.zoom_out()
                widget.zoom_in()
                self.assert_shown(widget.label)

    def test_simple_aligner_preview(self):
        from simple_aligner_app import SimplePreviewWidget

        for height, width in self.SHAPES:
            with self.subTest(size=(width, height)):
                widget = SimplePreviewWidget()
                self.addCleanup(widget.deleteLater)
                widget.set_base_image(np.full((height, width, 3), 255, np.uint8))
                widget.scale = 0.05
                widget._update_display()
                widget.fit_to_window()
                self.assert_shown(widget.label)

    def test_loading_a_thin_sheet_shows_its_thumbnail(self):
        for module_name, window_class in (("parts_mixer", "PartsMixerWindow"), ("mask_composer", "MaskComposerWindow")):
            with self.subTest(tool=module_name):
                module = importlib.import_module(module_name)
                window = open_window(self, module, window_class)
                with tempfile.TemporaryDirectory() as folder:
                    path = os.path.join(folder, "thin.png")
                    self.assertTrue(cv2_utils.save_image(path, np.full((2, 600, 4), 255, np.uint8)))
                    window._load_image(path)  # 2x2 で割り切れる、高さ 2px の表情シート
                self.assertIsNotNone(window.source_image)
                self.assertTrue(window.btn_process.isEnabled(), "読み込みが途中で止まった")
                self.assertFalse(window.drop_zone.pixmap().isNull())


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
