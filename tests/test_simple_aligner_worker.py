"""SimpleAligner の位置合わせを、窓とは別のスレッドで行うことを見張るテスト。

    uv run python -m unittest discover -s tests -v

前は、「選択画像を位置合わせ」「一括位置合わせ」「低スコアのみ再試行」が、窓のスレッドで
位置合わせしていた。その間は窓が固まり、進み具合とキャンセルは 1 枚ごとにしか効かなかった。
今は AlignWorker が 1 枚ずつ位置合わせし、結果を窓に返す。

位置合わせは、テストが合図するまで止めておける（Gate）。その間に、窓のイベントが回るか、
キャンセルや ほかの操作がどう扱われるかを見る。窓を閉じる時のことは test_close_while_aligning.py。

画面は出しません。設定（QSettings）は、一時フォルダの INI ファイルに差し替えます。
"""
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2_utils  # noqa: E402
from test_parts_mixer import SAMPLE  # noqa: E402
from test_saving import open_window  # noqa: E402
from test_simple_aligner_state import wait_for_alignment  # noqa: E402


def pump(app, seconds):
    """しばらく、Qt のイベントを回す。"""
    deadline = time.time() + seconds
    while time.time() < deadline:
        app.processEvents()
        time.sleep(0.005)


class Gate:
    """位置合わせ（Aligner.align）を、テストが通すまで 1 枚ずつ止めておく（let_through・open）。

    窓のスレッドで呼ばれた時は止めない（止めるとテストが進まない）。そうなったことは
    on_main_thread に残す（前の作りでは、ここが True になる）。
    """

    def __init__(self, app, module):
        self.app = app
        self.calls = []  # 位置合わせが始まった画像（呼ばれた順）
        self.on_main_thread = False
        self.permits = threading.Semaphore(0)
        original = module.Aligner.align

        def gated_align(aligner, base_image, target_image, base_mask=None):
            self.calls.append(target_image)
            if threading.current_thread() is threading.main_thread():
                self.on_main_thread = True
            elif not self.permits.acquire(timeout=30):
                raise TimeoutError("テストが位置合わせを進めませんでした")
            return original(aligner, base_image, target_image, base_mask=base_mask)

        self.patch = mock.patch.object(module.Aligner, "align", gated_align)

    def __enter__(self):
        self.patch.start()
        return self

    def __exit__(self, *exc):
        self.open()  # テストが途中で落ちても、止めたスレッドを残さない
        self.patch.stop()

    def wait_entered(self, count, seconds=30):
        """count 枚目の位置合わせが始まるまで、Qt のイベントを回して待つ。"""
        deadline = time.time() + seconds
        while len(self.calls) < count and time.time() < deadline:
            self.app.processEvents()
            time.sleep(0.005)
        assert len(self.calls) >= count, f"{count} 枚目の位置合わせが始まりませんでした"
        pump(self.app, 0.05)  # 始まった知らせ（進捗の表示）を窓に届ける

    def let_through(self, count=1):
        """止めている位置合わせを count 枚だけ進める。"""
        self.permits.release(count)

    def open(self):
        """残りを全部進める。"""
        self.let_through(1000)


class SimpleAlignerWorkerTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        import simple_aligner_app

        self.module = simple_aligner_app
        self.window = open_window(self, simple_aligner_app, "SimpleAlignerWindow")
        self.addCleanup(self.window.close)  # 処理が残っていても、止めてから閉じる（窓の closeEvent）
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

        # サンプルの 4 コマ（1 コマ 403x722）を別々の画像にし、左上をベース、残り 3 枚を差分にする
        sheet = cv2_utils.load_image_as_bgra(str(SAMPLE))
        h, w = sheet.shape[0] // 2, sheet.shape[1] // 2
        paths = []
        for i, (r, c) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            path = str(self.folder / f"piece{i}.png")
            cv2_utils.save_image(path, sheet[r * h:(r + 1) * h, c * w:(c + 1) * w])
            paths.append(path)
        with mock.patch.object(self.module.QFileDialog, "getOpenFileName", return_value=(paths[0], "")):
            self.window._load_base_image()
        with mock.patch.object(self.module.QFileDialog, "getOpenFileNames", return_value=(paths[1:], "")):
            self.window._add_images()
        self.assertEqual(len(self.window.images), 3)
        self.paths = paths

    def gate(self):
        return Gate(self.app, self.module)

    def list_texts(self):
        return [self.window.image_list.item(i).text() for i in range(self.window.image_list.count())]

    def test_the_window_keeps_working_while_an_image_is_aligned(self):
        from PySide6.QtCore import QTimer

        window = self.window
        window.image_list.setCurrentRow(0)
        first = window.images[0]
        with self.gate() as gate, mock.patch.object(self.module.QMessageBox, "information") as information:
            window._align_all()  # 前は、全部の位置合わせが終わるまで戻らなかった
            gate.wait_entered(1)
            self.assertFalse(gate.on_main_thread, "位置合わせが、窓のスレッドで動いている")
            ticks = []
            QTimer.singleShot(0, lambda: ticks.append("tick"))
            pump(self.app, 0.1)
            self.assertEqual(ticks, ["tick"], "位置合わせの途中で、窓のイベントが回らない")
            self.assertEqual(window.progress.labelText(), "位置合わせ中: piece1.png")
            self.assertEqual(window.progress.value(), 0)
            self.assertTrue(all(item.aligned_image is None for item in window.images))

            gate.let_through(1)   # 1 枚目だけ進める
            gate.wait_entered(2)  # 2 枚目が始まった（1 枚目の結果は窓に届いている）
            self.assertEqual(window.progress.labelText(), "位置合わせ中: piece2.png")
            self.assertEqual(window.progress.value(), 1)
            texts = self.list_texts()
            self.assertTrue(texts[0].startswith("✓") and texts[1].startswith("○"), texts)
            self.assertIn("実行済み: 1/3", window.lbl_status_summary.text())  # 数も 1 枚ごとに進む
            self.assertIs(window.preview.overlay_image, first.aligned_image)  # 選んでいる画像は、すぐ見せる
            gate.open()
            wait_for_alignment(window)
        self.assertEqual(len(gate.calls), 3)
        self.assertTrue(all(item.alignment_success for item in window.images))
        self.assertTrue(all(text.startswith("✓") for text in self.list_texts()), self.list_texts())
        information.assert_called_once()
        self.assertEqual(information.call_args.args[1:], ("完了", "一括位置合わせ完了\n3/3件成功"))
        self.assertIsNone(window.progress)  # 進捗の窓は片付けた

    def test_cancel_stops_after_the_image_being_aligned(self):
        from PySide6.QtWidgets import QPushButton

        window = self.window
        with self.gate() as gate, mock.patch.object(self.module.QMessageBox, "information") as information:
            window._align_all()
            gate.wait_entered(1)  # 1 枚目の位置合わせの途中で
            window.progress.findChild(QPushButton).click()  # 「キャンセル」を押す
            gate.open()
            wait_for_alignment(window)
        self.assertEqual(len(gate.calls), 1, "キャンセルのあとも、次の画像を位置合わせした")
        first, *rest = window.images
        self.assertTrue(first.alignment_success)  # 途中だった 1 枚は、終わらせて結果を入れる
        self.assertTrue(all(item.aligned_image is None for item in rest))
        texts = self.list_texts()
        self.assertTrue(texts[0].startswith("✓") and all(t.startswith("○") for t in texts[1:]), texts)
        information.assert_called_once()
        self.assertEqual(information.call_args.args[1], "中止")
        self.assertIn("1/3件を処理し、1件成功", information.call_args.args[2])

    def test_retrying_low_scores_runs_in_the_worker_too(self):
        from PySide6.QtWidgets import QPushButton

        window = self.window
        # 2 枚目だけ「要調整」の結果にしておく（ほかは位置合わせ済み・成功）
        with mock.patch.object(self.module.QMessageBox, "information"):
            window._align_all()
            wait_for_alignment(window)
        window.images[1].alignment_success, window.images[1].alignment_score = False, 0.1
        with self.gate() as gate, mock.patch.object(self.module.QMessageBox, "information") as information:
            window._align_low_score_only()
            gate.wait_entered(1)
            self.assertFalse(gate.on_main_thread, "再試行が、窓のスレッドで動いている")
            self.assertEqual(window.progress.labelText(), "再試行: piece2.png")
            self.assertIsNotNone(window.progress.findChild(QPushButton))
            gate.open()
            wait_for_alignment(window)
        self.assertEqual([image is window.images[1].image for image in gate.calls], [True])
        self.assertTrue(window.images[1].alignment_success)
        self.assertIn("低スコア再試行完了\n成功: 1/1", information.call_args.args[2])

    def test_changes_are_refused_while_aligning(self):
        # 「選択画像を位置合わせ」の間は窓を操作できる。入力・結果を変える操作は断る
        from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
        from PySide6.QtGui import QDropEvent

        window = self.window
        window.image_list.setCurrentRow(0)
        with self.gate() as gate, \
                mock.patch.object(self.module.QFileDialog, "getOpenFileName") as open_one, \
                mock.patch.object(self.module.QFileDialog, "getOpenFileNames") as open_many, \
                mock.patch.object(self.module.QFileDialog, "getSaveFileName") as save_one, \
                mock.patch.object(self.module.QFileDialog, "getExistingDirectory") as save_all, \
                mock.patch.object(self.module.QMessageBox, "warning") as warning, \
                mock.patch.object(self.module.QMessageBox, "information") as information:
            window._align_current()
            gate.wait_entered(1)
            self.assertIsNone(window.progress)  # 1 枚の時は、進捗の窓で窓を止めない
            for action in (window._load_base_image, window._add_images, window._clear_images,
                           window._save_current, window._save_all, window._align_current,
                           window._align_all, window._align_low_score_only, window._start_roi_select,
                           window._set_center_roi, window._on_clear_roi_clicked):
                action()
            mime = QMimeData()
            mime.setUrls([QUrl.fromLocalFile(self.paths[3])])
            window.dropEvent(QDropEvent(QPointF(5, 5), Qt.DropAction.CopyAction, mime,
                                        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
            for dialog in (open_one, open_many, save_one, save_all, warning, information):
                dialog.assert_not_called()
            self.assertEqual(len(window.images), 3)
            self.assertIsNone(window.roi)
            self.assertIn("処理中", window.statusBar().currentMessage())
            gate.open()
            wait_for_alignment(window)
        self.assertEqual(len(gate.calls), 1)
        self.assertTrue(window.images[0].alignment_success)
        self.assertEqual(window.statusBar().currentMessage(), "位置合わせ成功")

    def test_choosing_another_image_while_one_is_aligned(self):
        window = self.window
        window.image_list.setCurrentRow(0)
        first, second = window.images[:2]
        with self.gate() as gate:
            window._align_current()
            gate.wait_entered(1)
            window.image_list.setCurrentRow(1)  # 位置合わせの途中で、ほかの画像を選ぶ
            gate.open()
            wait_for_alignment(window)
        self.assertTrue(first.alignment_success)
        self.assertIsNone(second.aligned_image)
        self.assertIs(window.preview.overlay_image, second.image)  # 選び直した画像を見せたまま
        self.assertIn("未実行", window.lbl_status_detail.text())   # 詳細も、選び直した画像の物
        self.assertTrue(window.lbl_align_status.text().startswith("成功"))
        self.assertTrue(self.list_texts()[0].startswith("✓"))

    def test_an_error_in_one_image_does_not_stop_the_others(self):
        window = self.window
        broken = window.images[1].image
        original = self.module.Aligner.align

        def align(aligner, base_image, target_image, base_mask=None):
            if target_image is broken:
                raise RuntimeError("テスト用の失敗")
            return original(aligner, base_image, target_image, base_mask=base_mask)

        with mock.patch.object(self.module.Aligner, "align", align), \
                mock.patch.object(self.module.QMessageBox, "information") as information:
            window._align_all()
            wait_for_alignment(window)  # 前は、例外で一括の処理ごと止まった
        first, second, third = window.images
        self.assertTrue(first.alignment_success and third.alignment_success)
        self.assertFalse(second.alignment_success)
        self.assertIn("テスト用の失敗", second.alignment_error)
        self.assertEqual(second.aligned_image.shape, second.image.shape)  # 元の画像のまま
        self.assertIn("2/3件成功", information.call_args.args[2])

    def test_the_worker_keeps_qthreads_own_finished_signal(self):
        # 結果の知らせを finished と名付けると、QThread の「スレッドが終わった」合図を隠してしまう
        self.assertNotIn("finished", self.module.AlignWorker.__dict__)

    def test_stop_and_wait_on_a_worker_that_is_not_running(self):
        worker = self.module.AlignWorker(self.window.base_image, None, self.window.images)
        worker.stop_and_wait()  # 一度も始めていなくても、何も起きずに戻る
        self.assertFalse(worker.isRunning())


if __name__ == "__main__":
    unittest.main()
