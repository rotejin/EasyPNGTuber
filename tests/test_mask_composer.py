"""マスクが、何も言わずに消えないことを見張るテスト（Mask Composer・マスクのキャンバス）。

    uv run python -m unittest discover -s tests -v

画面は出しません。設定（QSettings）は、一時フォルダの INI ファイルに差し替えます。
"""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from test_parts_mixer import (  # noqa: E402
    EYE_AREA, MOUTH_AREA, SAMPLE, changed, processed_window, stroke, wait_until_processed,
)


def settle(app, seconds=0.5):
    """しばらく（プレビューの作り直しの待ち時間 200ms より長く）、Qt のイベントを回す。"""
    deadline = time.time() + seconds
    while time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)


def drag(canvas, area, moves):
    """マウスで、area の高さの真ん中を、moves 回に分けて左から右へなぞる。"""
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    y1, y2, x1, x2 = area
    y = (y1 + y2) // 2
    zoom = canvas.zoom_level

    def event(kind, x, button, buttons):
        point = QPointF(x * zoom, y * zoom)
        return QMouseEvent(kind, point, point, button, buttons, Qt.KeyboardModifier.NoModifier)

    left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    canvas.mousePressEvent(event(QEvent.Type.MouseButtonPress, x1, left, left))
    for i in range(1, moves + 1):
        canvas.mouseMoveEvent(event(QEvent.Type.MouseMove, x1 + (x2 - x1) * i // moves, none, left))
    canvas.mouseReleaseEvent(event(QEvent.Type.MouseButtonRelease, x2, left, none))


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
        cls.addClassCleanup(cls.settings_folder.cleanup)  # setUpClass が途中で失敗しても消す
        cls.app = QApplication.instance() or QApplication([])

        def temporary_settings(organization, application):
            path = os.path.join(cls.settings_folder.name, organization + "-" + application + ".ini")
            return QSettings(path, QSettings.Format.IniFormat)

        cls.patch = mock.patch.object(mask_composer, "QSettings", temporary_settings)
        cls.patch.start()
        cls.addClassCleanup(cls.patch.stop)  # setUpClass が途中で失敗しても、差し替えを戻す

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


class MaskComposerRerunAfterGridChangeTest(unittest.TestCase):
    """分割サイズを変えて戻したあとのやり直しでも、描いたマスクがあれば確かめる（Codex の指摘）。"""

    def test_rerun_after_changing_the_grid_and_back_asks_first(self):
        import mask_composer

        window, _ = processed_window(self, mask_composer, "MaskComposerWindow")
        stroke(window.mask_canvas, EYE_AREA)
        mask = window.mask_canvas.get_mask()
        window.combo_grid.setCurrentIndex(1)
        window.combo_grid.setCurrentIndex(0)
        self.assertEqual(window.items, [])
        worker = window.worker
        with mock.patch.object(mask_composer.QMessageBox, "question",
                               return_value=mask_composer.QMessageBox.StandardButton.No) as question:
            window._execute_process()
        question.assert_called_once()
        self.assertIs(window.worker, worker)  # 処理は始まっていない
        self.assertTrue(np.array_equal(window.mask_canvas.mask, mask))


class MaskComposerGridChangeSaveButtonsTest(unittest.TestCase):
    """分割サイズを変えて結果を捨てたら、保存のボタンは両方とも押せなくする。

    前は個別保存だけ止めていて、一括保存は押せたまま（押すと「保存できる画像がありません」と出た）。
    """

    def test_changing_the_grid_disables_both_save_buttons(self):
        import mask_composer

        window, app = processed_window(self, mask_composer, "MaskComposerWindow")
        self.assertTrue(window.btn_save.isEnabled())
        self.assertTrue(window.btn_save_current.isEnabled())
        window.combo_grid.setCurrentIndex(1)  # 3x3 にする（結果を捨てる）
        self.assertFalse(window.btn_save.isEnabled(), "結果を捨てたのに、一括保存が押せる")
        self.assertFalse(window.btn_save_current.isEnabled())
        window.combo_grid.setCurrentIndex(0)
        window._execute_process()  # やり直すと、また押せる
        wait_until_processed(window, app)
        self.assertTrue(window.btn_save.isEnabled())
        self.assertTrue(window.btn_save_current.isEnabled())


class MaskComposerPreviewTest(unittest.TestCase):
    """描いている間はプレビューを作り直さず、手を止めてから 1 回だけ作り直す。

    前は、マウスが動くたびに、全部の差分を合成し直していた（サンプルの大きさで 1 回 約 0.2 秒、
    1 コマ 1024px の 3x3 なら 約 2 秒）ので、描く線が遅れた。戻す・やり直し・クリアでは、
    2 回ずつ作り直していた。
    作り直した回数は、差分ごとに 1 回呼ばれる合成（compositor.composite）の回数で数える。
    """

    @classmethod
    def setUpClass(cls):
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        import mask_composer

        cls.mask_composer = mask_composer
        cls.settings_folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.settings_folder.cleanup)  # setUpClass が途中で失敗しても消す
        cls.app = QApplication.instance() or QApplication([])

        def temporary_settings(organization, application):
            path = os.path.join(cls.settings_folder.name, organization + "-" + application + ".ini")
            return QSettings(path, QSettings.Format.IniFormat)

        cls.patch = mock.patch.object(mask_composer, "QSettings", temporary_settings)
        cls.patch.start()
        cls.addClassCleanup(cls.patch.stop)  # setUpClass が途中で失敗しても、差し替えを戻す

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

    def setUp(self):
        window = self.window
        window.tab_preview.setCurrentIndex(1)  # 差分1（右上 = 口だけ違う）
        window.check_auto_trim.setChecked(False)
        window.mask_canvas.clear_mask()
        window.mask_canvas.clear_history()
        window._flush_previews()
        settle(self.app)

        composite = window.compositor.composite
        self.calls = []

        def counting_composite(*args, **kwargs):
            self.calls.append(1)
            return composite(*args, **kwargs)

        patcher = mock.patch.object(window.compositor, "composite", counting_composite)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.diffs = len(window.preview_widgets)  # 2x2 なら 3 枚
        assert self.diffs == 3

    def expected_merged(self, diff_index):
        """いまのマスクで、差分 diff_index をベースに合成した絵（保存されるべき絵）。"""
        window = self.window
        base = window.items[window.base_index].aligned_image
        diff = window.items[diff_index].aligned_image
        compositor = self.mask_composer.Compositor(self.mask_composer.CompositeConfig())
        masked = compositor.apply_mask_to_diff(diff, window.mask_canvas.mask, window.slider_feather.value())
        return compositor.composite(base, masked)

    def test_drawing_does_not_rebuild_the_previews_until_the_hand_stops(self):
        drag(self.window.mask_canvas, MOUTH_AREA, 20)
        self.assertEqual(len(self.calls), 0, "描いている間に、プレビューを作り直した")
        settle(self.app)
        self.assertEqual(len(self.calls), self.diffs, "手を止めたあと、ちょうど 1 回作り直す")

    def test_undo_rebuilds_the_previews_once(self):
        drag(self.window.mask_canvas, MOUTH_AREA, 5)
        settle(self.app)
        self.calls.clear()
        self.window._on_undo()
        settle(self.app)
        self.assertFalse(self.window.mask_canvas.has_mask())
        self.assertEqual(len(self.calls), self.diffs)

    def test_redo_rebuilds_the_previews_once(self):
        drag(self.window.mask_canvas, MOUTH_AREA, 5)
        settle(self.app)
        self.window._on_undo()
        settle(self.app)
        self.calls.clear()
        self.window._on_redo()
        settle(self.app)
        self.assertTrue(self.window.mask_canvas.has_mask())
        self.assertEqual(len(self.calls), self.diffs)

    def test_clear_rebuilds_the_previews_once(self):
        drag(self.window.mask_canvas, MOUTH_AREA, 5)
        settle(self.app)
        self.calls.clear()
        self.window._clear_mask()
        settle(self.app)
        self.assertFalse(self.window.mask_canvas.has_mask())
        self.assertEqual(len(self.calls), self.diffs)

    def test_moving_the_feather_slider_rebuilds_the_previews_once(self):
        drag(self.window.mask_canvas, MOUTH_AREA, 5)
        settle(self.app)
        self.calls.clear()
        for value in (3, 6, 9, 12, 15):
            self.window.slider_feather.setValue(value)
        self.assertEqual(len(self.calls), 0)
        settle(self.app)
        self.assertEqual(len(self.calls), self.diffs)

    def test_saving_this_tab_right_after_drawing_saves_the_new_mask(self):
        import cv2_utils

        composer = self.mask_composer
        drag(self.window.mask_canvas, MOUTH_AREA, 5)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "this_tab.png")
            with mock.patch.object(composer.QFileDialog, "getSaveFileName", return_value=(path, "")), \
                    mock.patch.object(composer.QMessageBox, "information"), \
                    mock.patch.object(composer.QMessageBox, "warning") as warning:
                self.window._save_current()  # 手を止めて 200ms たつ前に保存する
            warning.assert_not_called()
            saved = cv2_utils.load_image(path)
        self.assertIsNotNone(saved)
        base = self.window.items[self.window.base_index].aligned_image
        self.assertGreater(changed(saved, base, MOUTH_AREA), 300, "保存した絵に、描いたマスクが入っていない")
        self.assertTrue(np.array_equal(saved, self.expected_merged(1)))

    def test_saving_all_right_after_drawing_saves_the_new_mask(self):
        import cv2_utils

        composer = self.mask_composer
        drag(self.window.mask_canvas, MOUTH_AREA, 5)
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(composer.QFileDialog, "getExistingDirectory", return_value=folder), \
                    mock.patch.object(composer.QMessageBox, "information"), \
                    mock.patch.object(composer.QMessageBox, "warning") as warning:
                self.window._save_all()  # 手を止めて 200ms たつ前に保存する
            warning.assert_not_called()
            saved = cv2_utils.load_image(os.path.join(folder, "tomari_sample_02_merged_右上.png"))
        self.assertIsNotNone(saved)
        base = self.window.items[self.window.base_index].aligned_image
        self.assertGreater(changed(saved, base, MOUTH_AREA), 300, "保存した絵に、描いたマスクが入っていない")
        self.assertTrue(np.array_equal(saved, self.expected_merged(1)))


if __name__ == "__main__":
    unittest.main()
