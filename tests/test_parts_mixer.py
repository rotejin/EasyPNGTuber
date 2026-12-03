"""Parts Mixer の、目と口の取り違えを見張るテスト。

    uv run python -m unittest discover -s tests -v

同梱のサンプル（左上=そのまま、右上=口だけ違う、左下=目だけ違う）を読み込み、
位置合わせのあと、目と口の辺りにマスクを置いて、4 パターンを作らせます。
「目ON」の絵は目の辺りだけ、「口ON」の絵は口の辺りだけが、ベースと違うはずです。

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

import numpy as np  # noqa: E402

SAMPLE = ROOT / "sample" / "tomari_sample.png"

# サンプルの 1 コマ（403x722）の中での、目と口の辺り（y1, y2, x1, x2）
EYE_AREA = (175, 252, 95, 300)
MOUTH_AREA = (252, 298, 150, 250)


def changed(image, base, area):
    """area の中で、base と大きく違う画素の数。"""
    y1, y2, x1, x2 = area
    a = image[y1:y2, x1:x2, :3].astype(np.int16)
    b = base[y1:y2, x1:x2, :3].astype(np.int16)
    return int((np.abs(a - b).max(axis=2) > 40).sum())


def wait_until_processed(window, app):
    """「分割＆位置合わせ」の処理（別スレッド）が終わり、結果が窓に届くまで待つ。"""
    deadline = time.time() + 120
    while window.worker is not None and window.worker.isRunning() and time.time() < deadline:
        app.processEvents()
        time.sleep(0.02)
    for _ in range(20):
        app.processEvents()
    assert window.worker is None or not window.worker.isRunning(), "位置合わせが終わりませんでした"


def collect_garbage_now():
    """捨てた窓を、いま（ほかの処理のスレッドが動いていない時に）片付ける。

    テストごとに作って捨てた窓が、あとの別のテストの位置合わせ（別のスレッド）の最中に
    ガベージコレクションで片付けられると、テストの実行ごと止まった（Fatal Python error: Aborted。
    2026-11-28、Windows・PySide6 6.12）。後始末の最後で片付けると止まらない。
    TODO: 要確認 - なぜその瞬間に止まるのか（どの Qt の物の片付けか）は、突き止めていない。
    アプリの中では窓を途中で捨てないので、テストの作りの問題として扱った。
    """
    import gc

    gc.collect()


def release_class_window(cls):
    """クラスで 1 つ使った窓（cls.window）を閉じ、クラスから外して、いま片付ける（tearDownClass 用）。

    閉じるだけでクラスに持たせたままだと、窓は Python が終わる時（QApplication を消した後）に、
    クラスの片付けと一緒に消される。ubuntu の Python 3.10 では、そこでメモリが壊れ、テストが
    全部通った後に落ちた（double free or corruption。2026-12-03、PySide6 6.12）。
    """
    wait_until_processed(cls.window, cls.app)
    cls.window.close()
    cls.app.processEvents()
    del cls.window
    collect_garbage_now()


def processed_window(test, module, window_class):
    """設定を一時フォルダの INI に差し替えて窓を作り、サンプルで「分割＆位置合わせ」まで済ませる。

    後始末（処理の終わりを待つ・窓を閉じる・捨てた窓を片付ける・設定を消す）は test に登録する。
    """
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    folder = tempfile.TemporaryDirectory()
    test.addCleanup(folder.cleanup)

    def temporary_settings(organization, application):
        return QSettings(os.path.join(folder.name, organization + "-" + application + ".ini"), QSettings.Format.IniFormat)

    with mock.patch.object(module, "QSettings", temporary_settings):
        window = getattr(module, window_class)()
    assert window.settings.format() == QSettings.Format.IniFormat
    test.addCleanup(collect_garbage_now)  # 後始末は逆順に走るので、これは閉じたあと
    test.addCleanup(window.close)
    test.addCleanup(wait_until_processed, window, app)
    window._load_image(str(SAMPLE))
    window._execute_process()
    wait_until_processed(window, app)
    assert window.items, "位置合わせが終わりませんでした"
    return window, app


def stroke(canvas, area):
    """マウスで、area の高さの真ん中を、左から右へ 1 回なぞる（押す → 動かす → 離す）。"""
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    y1, y2, x1, x2 = area
    y = (y1 + y2) // 2
    zoom = canvas.zoom_level

    def event(kind, x, buttons):
        point = QPointF(x * zoom, y * zoom)
        return QMouseEvent(kind, point, point, Qt.MouseButton.LeftButton, buttons, Qt.KeyboardModifier.NoModifier)

    left = Qt.MouseButton.LeftButton
    canvas.mousePressEvent(event(QEvent.Type.MouseButtonPress, x1, left))
    canvas.mouseMoveEvent(event(QEvent.Type.MouseMove, x2, left))
    canvas.mouseReleaseEvent(event(QEvent.Type.MouseButtonRelease, x2, Qt.MouseButton.NoButton))


class PartsMixerTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        import parts_mixer

        cls.parts_mixer = parts_mixer
        cls.settings_folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.settings_folder.cleanup)  # setUpClass が途中で失敗しても消す
        cls.app = QApplication.instance() or QApplication([])

        def temporary_settings(organization, application):
            path = os.path.join(cls.settings_folder.name, organization + "-" + application + ".ini")
            return QSettings(path, QSettings.Format.IniFormat)

        cls.patch = mock.patch.object(parts_mixer, "QSettings", temporary_settings)
        cls.patch.start()
        cls.addClassCleanup(cls.patch.stop)  # setUpClass が途中で失敗しても、差し替えを戻す

        cls.window = parts_mixer.PartsMixerWindow()
        assert cls.window.settings.format() == QSettings.Format.IniFormat
        cls.window._load_image(str(SAMPLE))
        cls.window._execute_process()
        wait_until_processed(cls.window, cls.app)
        assert cls.window.items, "位置合わせが終わりませんでした"

        # 初期値の割り当てのまま、目と口の辺りにマスクを置いて、4 パターンを作る
        for canvas, (y1, y2, x1, x2) in ((cls.window.eye_canvas, EYE_AREA), (cls.window.mouth_canvas, MOUTH_AREA)):
            canvas.mask.fill(0)
            canvas.mask[y1:y2, x1:x2] = 255
        cls.window._do_update_previews()
        cls.patterns = dict(zip(parts_mixer.PATTERN_NAMES, cls.window.generated_patterns))
        cls.base = cls.window.items[cls.window.base_index].aligned_image

    @classmethod
    def tearDownClass(cls):
        release_class_window(cls)

    def test_default_sources_match_the_sample_sheet(self):
        # 左下（index 2）は目だけ、右上（index 1）は口だけが、左上と違う
        self.assertEqual(self.window.base_index, 0)
        self.assertEqual(self.window.eye_source_index, 2)
        self.assertEqual(self.window.mouth_source_index, 1)
        eye_source = self.window.items[self.window.eye_source_index].aligned_image
        mouth_source = self.window.items[self.window.mouth_source_index].aligned_image
        self.assertGreater(changed(eye_source, self.base, EYE_AREA), 500)
        self.assertEqual(changed(eye_source, self.base, MOUTH_AREA), 0)
        self.assertGreater(changed(mouth_source, self.base, MOUTH_AREA), 300)
        self.assertEqual(changed(mouth_source, self.base, EYE_AREA), 0)

    def test_four_patterns_are_made(self):
        self.assertEqual(len(self.window.generated_patterns), 4)
        self.assertEqual(
            self.parts_mixer.PATTERN_NAMES,
            ("eyeOFF_mouthOFF", "eyeON_mouthOFF", "eyeOFF_mouthON", "eyeON_mouthON"),
        )

    def test_eye_off_mouth_off_is_the_base(self):
        image = self.patterns["eyeOFF_mouthOFF"]
        self.assertEqual(changed(image, self.base, EYE_AREA), 0)
        self.assertEqual(changed(image, self.base, MOUTH_AREA), 0)

    def test_eye_on_changes_only_the_eyes(self):
        image = self.patterns["eyeON_mouthOFF"]
        self.assertGreater(changed(image, self.base, EYE_AREA), 500)
        self.assertEqual(changed(image, self.base, MOUTH_AREA), 0)

    def test_mouth_on_changes_only_the_mouth(self):
        image = self.patterns["eyeOFF_mouthON"]
        self.assertEqual(changed(image, self.base, EYE_AREA), 0)
        self.assertGreater(changed(image, self.base, MOUTH_AREA), 300)

    def test_both_on_changes_both(self):
        image = self.patterns["eyeON_mouthON"]
        self.assertGreater(changed(image, self.base, EYE_AREA), 500)
        self.assertGreater(changed(image, self.base, MOUTH_AREA), 300)

    def test_saved_files_match_their_names(self):
        # 「4パターン一括保存」で出るファイルも、名前どおりの絵になっている
        import cv2_utils

        mixer = self.parts_mixer
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(mixer.QFileDialog, "getExistingDirectory", return_value=folder), \
                mock.patch.object(mixer.QMessageBox, "information"), \
                mock.patch.object(mixer.QMessageBox, "warning") as warning:
            self.window.check_auto_trim.setChecked(False)
            self.window._save_all()
            warning.assert_not_called()
            saved = {
                name: cv2_utils.load_image(os.path.join(folder, "tomari_sample_" + name + ".png"))
                for name in mixer.PATTERN_NAMES
            }
        for name, image in saved.items():
            self.assertIsNotNone(image, name)
        self.assertGreater(changed(saved["eyeON_mouthOFF"], self.base, EYE_AREA), 500)
        self.assertEqual(changed(saved["eyeON_mouthOFF"], self.base, MOUTH_AREA), 0)
        self.assertEqual(changed(saved["eyeOFF_mouthON"], self.base, EYE_AREA), 0)
        self.assertGreater(changed(saved["eyeOFF_mouthON"], self.base, MOUTH_AREA), 300)

    def test_preview_labels_are_in_the_same_order(self):
        labels = self.window.quad_preview._labels
        self.assertEqual(labels, ["目OFF 口OFF", "目ON 口OFF", "目OFF 口ON", "目ON 口ON"])


class MaskKeepingTest(unittest.TestCase):
    """描いた目・口のマスクが、ベースやソースを選び直しても消えない。

    前は、ベースを変えると、目・口の両方のマスクと Undo の履歴が、何も言わずに消えていた。
    ソースを変えた時（「低スコア候補を自動選択」も）は、変えた側が消えていた。
    """

    @classmethod
    def setUpClass(cls):
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        import parts_mixer

        cls.parts_mixer = parts_mixer
        cls.settings_folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.settings_folder.cleanup)  # setUpClass が途中で失敗しても消す
        cls.app = QApplication.instance() or QApplication([])

        def temporary_settings(organization, application):
            path = os.path.join(cls.settings_folder.name, organization + "-" + application + ".ini")
            return QSettings(path, QSettings.Format.IniFormat)

        cls.patch = mock.patch.object(parts_mixer, "QSettings", temporary_settings)
        cls.patch.start()
        cls.addClassCleanup(cls.patch.stop)  # setUpClass が途中で失敗しても、差し替えを戻す

        cls.window = parts_mixer.PartsMixerWindow()
        assert cls.window.settings.format() == QSettings.Format.IniFormat
        cls.window._load_image(str(SAMPLE))
        cls.window._execute_process()
        wait_until_processed(cls.window, cls.app)
        assert cls.window.items, "位置合わせが終わりませんでした"

    @classmethod
    def tearDownClass(cls):
        release_class_window(cls)

    def setUp(self):
        # 位置合わせの直後と同じ、初期の割り当て・マスクなしに戻してから、目と口を 1 回ずつなぞる
        self.window._update_combos()
        self.window._update_canvases()
        stroke(self.window.eye_canvas, EYE_AREA)
        stroke(self.window.mouth_canvas, MOUTH_AREA)
        self.eye_mask = self.window.eye_canvas.get_mask()
        self.mouth_mask = self.window.mouth_canvas.get_mask()
        assert self.eye_mask.any() and self.mouth_mask.any(), "マスクを描けませんでした"

    def tearDown(self):
        # 処理を始めたテスト（失敗した時も）のあとは、終わるまで待つ。
        # 待たずに次の処理を始めると、動いているスレッドが壊されて、テストごと落ちる。
        wait_until_processed(self.window, self.app)

    def assertMasksKept(self):
        self.assertTrue(np.array_equal(self.window.eye_canvas.mask, self.eye_mask), "目のマスクが変わった")
        self.assertTrue(np.array_equal(self.window.mouth_canvas.mask, self.mouth_mask), "口のマスクが変わった")
        self.assertEqual(len(self.window.eye_canvas._history), 1, "目の Undo の履歴が変わった")
        self.assertEqual(len(self.window.mouth_canvas._history), 1, "口の Undo の履歴が変わった")

    def test_changing_the_base_keeps_both_masks_and_their_history(self):
        self.window.combo_base.setCurrentIndex(3)
        self.assertEqual(self.window.base_index, 3)
        self.assertMasksKept()

    def test_undo_still_works_after_changing_the_base(self):
        self.window.combo_base.setCurrentIndex(3)
        self.assertTrue(self.window.eye_canvas.undo())
        self.assertFalse(self.window.eye_canvas.has_mask())  # なぞる前（マスクなし）に戻る
        self.assertTrue(self.window.eye_canvas.redo())
        self.assertTrue(np.array_equal(self.window.eye_canvas.mask, self.eye_mask))

    def test_changing_the_base_replaces_only_the_overlay(self):
        items = self.window.items
        self.window.combo_base.setCurrentIndex(3)
        for canvas, source in ((self.window.eye_canvas, 2), (self.window.mouth_canvas, 1)):
            self.assertTrue(np.array_equal(canvas._overlay_image, items[3].aligned_image))
            self.assertTrue(np.array_equal(canvas.base_image, items[source].aligned_image))

    def test_the_four_patterns_use_the_new_base(self):
        self.window.combo_base.setCurrentIndex(3)
        self.window._do_update_previews()
        self.assertTrue(np.array_equal(self.window.generated_patterns[0], self.window.items[3].aligned_image))

    def test_changing_the_eye_source_keeps_its_mask(self):
        self.window.combo_eye.setCurrentIndex(3)
        self.assertEqual(self.window.eye_source_index, 3)
        self.assertTrue(np.array_equal(self.window.eye_canvas.base_image, self.window.items[3].aligned_image))
        self.assertMasksKept()

    def test_changing_the_mouth_source_keeps_its_mask(self):
        self.window.combo_mouth.setCurrentIndex(3)
        self.assertEqual(self.window.mouth_source_index, 3)
        self.assertTrue(np.array_equal(self.window.mouth_canvas.base_image, self.window.items[3].aligned_image))
        self.assertMasksKept()

    def test_auto_select_of_low_score_sources_keeps_the_masks(self):
        before = (self.window.eye_source_index, self.window.mouth_source_index)
        self.window._auto_select_low_score_sources()
        self.assertNotEqual((self.window.eye_source_index, self.window.mouth_source_index), before)
        self.assertMasksKept()

    def test_rerun_asks_first_and_keeps_the_masks_when_declined(self):
        mixer = self.parts_mixer
        worker, items = self.window.worker, self.window.items
        with mock.patch.object(mixer.QMessageBox, "question", return_value=mixer.QMessageBox.StandardButton.No) as question:
            self.window._execute_process()
        question.assert_called_once()
        self.assertIn("マスク", question.call_args.args[2])
        self.assertIs(self.window.worker, worker)  # 処理は始まっていない
        self.assertIs(self.window.items, items)
        self.assertMasksKept()

    def test_rerun_clears_the_masks_when_accepted(self):
        mixer = self.parts_mixer
        worker = self.window.worker
        with mock.patch.object(mixer.QMessageBox, "question", return_value=mixer.QMessageBox.StandardButton.Yes) as question:
            self.window._execute_process()
        question.assert_called_once()
        self.assertIsNot(self.window.worker, worker)
        wait_until_processed(self.window, self.app)
        self.assertEqual(len(self.window.items), 4)
        self.assertFalse(self.window.eye_canvas.has_mask())
        self.assertFalse(self.window.mouth_canvas.has_mask())

    def test_rerun_without_masks_does_not_ask(self):
        self.window.eye_canvas.clear_mask()
        self.window.mouth_canvas.clear_mask()
        mixer = self.parts_mixer
        with mock.patch.object(mixer.QMessageBox, "question") as question:
            self.window._execute_process()
        question.assert_not_called()
        wait_until_processed(self.window, self.app)
        self.assertEqual(len(self.window.items), 4)


class NewImageResetTest(unittest.TestCase):
    """新しい画像を読んだら、キャンバス・プレビュー・「処理済み」の表示を、処理前の状態に戻す。

    前は、前の画像とマスクがキャンバスに残り、ボタンも「処理済み（再実行）」のままだった。
    やり直しの確認は「キャンバスにマスクがあるか」で決めるので、ここで空にしておかないと、
    前の画像のマスクのことで確認が出てしまう。窓の状態を大きく変えるので、テストごとに新しい窓を使う。
    """

    def setUp(self):
        import parts_mixer

        self.module = parts_mixer
        self.window, self.app = processed_window(self, parts_mixer, "PartsMixerWindow")
        stroke(self.window.eye_canvas, EYE_AREA)
        stroke(self.window.mouth_canvas, MOUTH_AREA)

    def test_the_grid_is_fixed_to_2x2(self):
        # Parts Mixer は 2x2 だけ（分割サイズを変えて結果が空になる道は無い。Mask Composer にはある）
        grid = self.window.combo_grid
        self.assertEqual([grid.itemData(i) for i in range(grid.count())], [2])

    def test_loading_a_new_image_resets_the_canvases_and_does_not_ask(self):
        window, module = self.window, self.module
        window._do_update_previews()  # プレビューは処理の 0.2 秒後に作られるので、ここで作っておく
        self.assertTrue(all(preview.base_image is not None for preview in window.quad_preview._previews))
        self.assertEqual(window.btn_process.text(), "[OK] 処理済み（再実行）")
        with tempfile.TemporaryDirectory() as folder:
            copy = os.path.join(folder, "another_sheet.png")
            Path(copy).write_bytes(SAMPLE.read_bytes())
            window._load_image(copy)
        for canvas in (window.eye_canvas, window.mouth_canvas):
            self.assertFalse(canvas.has_mask())
            self.assertEqual(canvas._history, [])
            self.assertIsNone(canvas._overlay_image)
        self.assertTrue(all(preview.base_image is None for preview in window.quad_preview._previews))
        self.assertEqual(window.btn_process.text(), "分割＆位置合わせ")
        with mock.patch.object(module.QMessageBox, "question") as question:
            window._execute_process()
        question.assert_not_called()
        wait_until_processed(window, self.app)
        self.assertEqual(len(window.items), 4)


if __name__ == "__main__":
    unittest.main()
