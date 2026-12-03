"""入力を変えた時のリセットと、ズームの上限・下限が、どの道でもそろっていることを見張るテスト。

    uv run python -m unittest discover -s tests -v

- Mask Composer は、画像の読み込みと分割サイズの変更で、前の結果を捨てる処理を別々に書いていた。
  そのため、処理のボタンの文字が食い違っていた（読み込みの後だけ「[ ] 分割＆位置合わせ」）。
  Parts Mixer も同じで、分割サイズを変えた時は、ボタンが「処理済み（再実行）」のままだった
  （Parts Mixer は 2x2 だけなので、画面からは通らない道）。今はどちらも _discard_results を通る。
- プレビューを並べる窓（Mask Composer・Parts Mixer）では、ボタンで拡大できるのは 300% まで
  なのに、プレビューの上でホイールを回すと、そのプレビューだけ 500% まで拡大できた。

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

from test_parts_mixer import SAMPLE, processed_window  # noqa: E402
from test_saving import open_window  # noqa: E402


def setUpModule():
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])


def button_look(window):
    return window.btn_process.text(), window.btn_process.styleSheet()


def wheel_up(widget):
    """プレビューに届くホイール（中のスクロール欄がスクロールに使わなかった時に、ここまで来る）"""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    point = QPointF(widget.width() / 2, widget.height() / 2)
    event = QWheelEvent(point, widget.mapToGlobal(point), QPoint(0, 0), QPoint(0, 120), Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(widget, event)


class MaskComposerInputChangeTest(unittest.TestCase):
    """読み込みと分割サイズの変更は、同じように前の結果を捨てる。"""

    def setUp(self):
        import mask_composer

        self.module = mask_composer
        self.window, self.app = processed_window(self, mask_composer, "MaskComposerWindow")
        self.processed_look = button_look(self.window)
        self.window._schedule_previews()  # プレビューの作り直しを待っている所で、入力を変える

    def discarded_state(self):
        window = self.window
        return {
            "items": window.items,
            "composited_images": window.composited_images,
            "button": button_look(window),
            "is_processed": window.is_processed,
            "save_all": window.btn_save.isEnabled(),
            "save_current": window.btn_save_current.isEnabled(),
            "preview_update_pending": window._preview_timer.isActive(),
        }

    def test_the_button_shows_processed_after_processing(self):
        self.assertEqual(self.processed_look[0], "[OK] 処理済み（再実行）")
        self.assertIn("#16a34a", self.processed_look[1])

    def test_loading_and_changing_the_grid_reset_the_same_things(self):
        window, module = self.window, self.module
        fresh = open_window(self, module, "MaskComposerWindow")
        expected = {
            "items": [],
            "composited_images": [],
            "button": button_look(fresh),  # 窓を開いた時と同じ（前は、読み込みの後だけ「[ ] 分割＆位置合わせ」）
            "is_processed": False,
            "save_all": False,
            "save_current": False,
            "preview_update_pending": False,
        }
        self.assertEqual(expected["button"][0], "分割＆位置合わせ")

        with tempfile.TemporaryDirectory() as folder:
            copy = os.path.join(folder, "another_sheet.png")
            Path(copy).write_bytes(SAMPLE.read_bytes())
            window._load_image(copy)
        self.assertEqual(self.discarded_state(), expected, "新しい画像を読んだ時")

        window._execute_process()
        from test_parts_mixer import wait_until_processed

        wait_until_processed(window, self.app)
        self.assertEqual(button_look(window), self.processed_look)
        window._schedule_previews()
        with mock.patch.object(module.QMessageBox, "warning"):  # 見本は 3x3 で割り切れない
            window.combo_grid.setCurrentIndex(1)
        self.assertEqual(self.discarded_state(), expected, "分割サイズを変えた時")

    def test_changing_the_grid_keeps_the_drawn_mask(self):
        # 分割サイズを変えても、描いたマスクは消さない（やり直す時に、消してよいかを確かめる）。
        # 新しい画像を読んだ時は消す
        from test_parts_mixer import EYE_AREA, stroke

        window, module = self.window, self.module
        stroke(window.mask_canvas, EYE_AREA)
        with mock.patch.object(module.QMessageBox, "warning"):  # 見本は 3x3 で割り切れない
            window.combo_grid.setCurrentIndex(1)
        self.assertTrue(window.mask_canvas.mask.any())
        window.combo_grid.setCurrentIndex(0)  # 2x2 に戻してから読む（3x3 のままだと、見本は読めない）
        self.assertTrue(window.mask_canvas.mask.any())
        with mock.patch.object(module.QMessageBox, "warning") as warning:
            window._load_image(str(SAMPLE))
        warning.assert_not_called()
        self.assertFalse(window.mask_canvas.mask.any())


class PartsMixerInputChangeTest(unittest.TestCase):

    def test_changing_the_grid_resets_like_loading(self):
        # Parts Mixer は 2x2 だけなので、画面からは分割サイズを変えられない。変えられるようにした時に、
        # ボタンが「処理済み（再実行）」のまま残らないよう、読み込みと同じリセットを通ることを見ておく
        import parts_mixer

        window, _ = processed_window(self, parts_mixer, "PartsMixerWindow")
        fresh = open_window(self, parts_mixer, "PartsMixerWindow")
        self.assertEqual(window.btn_process.text(), "[OK] 処理済み（再実行）")
        window._schedule_preview_update()
        window._on_grid_changed(0)
        self.assertEqual(button_look(window), button_look(fresh))
        self.assertEqual((window.items, window.generated_patterns), ([], []))
        self.assertFalse(window.btn_save.isEnabled())
        self.assertFalse(window.combo_eye.isEnabled())
        self.assertFalse(window.btn_auto_select_sources.isEnabled())
        self.assertFalse(window._preview_timer.isActive())
        self.assertTrue(window.btn_process.isEnabled())  # 見本は 2 で割り切れるので、やり直せる


class MaskComposerPreviewFitTest(unittest.TestCase):
    """「ウィンドウに合わせる」の後は、どのタブのプレビューも、表示と同じ倍率になる。

    前はプレビューごとに合わせていたので、隠れている差分のタブは、欄の大きさがまだ決まっておらず、
    見えているタブより小さく合わせていた（本物の窓で ベース 91%・差分 64%、表示は 91%）。
    その差分のタブで縮小を押すと、逆に大きくなった。
    """

    def test_every_tab_gets_the_fitted_scale(self):
        import mask_composer

        window, app = processed_window(self, mask_composer, "MaskComposerWindow")
        window.resize(1400, 900)
        window.show()  # 隠れているタブがあるのは、窓が出ている時
        for _ in range(10):
            app.processEvents()
        window._preview_fit()
        previews = [window.preview_base] + window.preview_widgets
        self.assertEqual(len({preview.scale for preview in previews}), 1,
                         f"タブごとに倍率が違う: {[round(preview.scale, 3) for preview in previews]}")
        self.assertEqual(window.preview_zoom_level, previews[0].scale)
        self.assertEqual(window.lbl_preview_zoom.text(), f"{int(previews[0].scale * 100)}%")

        window.tab_preview.setCurrentIndex(1)
        before = window.preview_widgets[0].scale
        window._preview_zoom_out()
        self.assertLess(window.preview_widgets[0].scale, before, "縮小したのに大きくなった")

    def test_fit_without_an_image_shows_100_percent_everywhere(self):
        import mask_composer

        window = open_window(self, mask_composer, "MaskComposerWindow")
        window._preview_zoom_in()
        window._preview_fit()  # 画像が無い時は 100% に戻す（表示だけでなく、プレビューの倍率も）
        self.assertEqual(window.lbl_preview_zoom.text(), "100%")
        self.assertTrue(all(preview.scale == 1.0 for preview in [window.preview_base] + window.preview_widgets))


class PreviewZoomLimitTest(unittest.TestCase):
    """並べたプレビューは、ホイールでも、ボタンと同じ上限・下限で止まる。"""

    def tools(self):
        import mask_composer
        import parts_mixer

        composer = open_window(self, mask_composer, "MaskComposerWindow")
        mixer = open_window(self, parts_mixer, "PartsMixerWindow")
        return (
            ("Mask Composer", composer, [composer.preview_base] + composer.preview_widgets),
            ("Parts Mixer", mixer, mixer.quad_preview._previews),
        )

    def test_the_wheel_stops_where_the_buttons_stop(self):
        from preview_widget import PreviewWidget

        for name, window, previews in self.tools():
            with self.subTest(tool=name):
                self.assertTrue(previews)
                for _ in range(20):
                    wheel_up(previews[0])
                self.assertEqual(previews[0].scale, PreviewWidget.GROUP_MAX_SCALE, "ホイールで上限を越えた")
                for _ in range(20):
                    window._preview_zoom_in()
                self.assertEqual(window.preview_zoom_level, PreviewWidget.GROUP_MAX_SCALE)
                self.assertTrue(all(preview.scale == PreviewWidget.GROUP_MAX_SCALE for preview in previews))
                for _ in range(40):
                    window._preview_zoom_out()
                self.assertEqual(window.preview_zoom_level, PreviewWidget.MIN_SCALE)
                self.assertTrue(all(preview.scale == PreviewWidget.MIN_SCALE for preview in previews))

    def test_mask_composer_keeps_the_limit_after_rebuilding_the_tabs(self):
        # 分割サイズやベースを変えると、プレビューを作り直す。作り直した物も、同じ上限にする
        from preview_widget import PreviewWidget

        name, window, _ = self.tools()[0]
        window.combo_grid.setCurrentIndex(1)
        previews = [window.preview_base] + window.preview_widgets
        self.assertEqual(len(previews), 9)
        self.assertTrue(all(preview.max_scale == PreviewWidget.GROUP_MAX_SCALE for preview in previews))

    def test_a_single_preview_still_goes_up_to_its_own_limit(self):
        # 1 つだけで使う時（並べない時）の上限は、前と同じ
        from preview_widget import PreviewWidget

        preview = PreviewWidget()
        self.addCleanup(preview.deleteLater)
        for _ in range(20):
            wheel_up(preview)
        self.assertEqual(preview.scale, PreviewWidget.MAX_SCALE)
        self.assertEqual(PreviewWidget.MAX_SCALE, 5.0)

    def test_mask_canvas_limits(self):
        from mask_canvas import MaskCanvas

        canvas = MaskCanvas()
        self.addCleanup(canvas.deleteLater)
        canvas.set_zoom(100.0)
        self.assertEqual(canvas.zoom_level, MaskCanvas.MAX_ZOOM)
        canvas.set_zoom(0.0)
        self.assertEqual(canvas.zoom_level, MaskCanvas.MIN_ZOOM)


if __name__ == "__main__":
    unittest.main()
