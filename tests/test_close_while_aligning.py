"""位置合わせの処理中に窓を閉じても、アプリが落ちないことを見張るテスト。

    uv run python -m unittest discover -s tests -v

前は、処理中に「キャンセル → その 1 枚が終わる前に窓を閉じる」と、動いているスレッドが
壊されて、アプリの終わりに落ちていた（QThread: Destroyed while thread is still running、
Windows では終了コード 0xC0000409）。落ちるとテストごと終わるので、別のプロセスで試す。
キャンセルを押さずに閉じた時（タスクバーから閉じる など）も試す。SimpleAligner も、
位置合わせを別のスレッドで行うようになったので、同じことを試す。

画面は出しません。設定（QSettings）は、一時フォルダの INI ファイルに差し替えます。
"""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SAMPLE = ROOT / "sample" / "tomari_sample.png"

# 別のプロセスで動かす: 大きな画像で処理を始め、キャンセルして、すぐ窓を閉じる
CHILD = r'''
import gc
import os
import sys
from unittest import mock

root, work, which, how = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sys.path.insert(0, root)
os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox

module = __import__(which)


def temporary_settings(organization, application):
    return QSettings(os.path.join(work, organization + "-" + application + ".ini"), QSettings.Format.IniFormat)


app = QApplication([])
with mock.patch.object(module, "QSettings", temporary_settings):
    window = module.PartsMixerWindow() if which == "parts_mixer" else module.MaskComposerWindow()

# 1 枚の位置合わせに時間がかかるよう、大きな画像にする
sheet = np.random.default_rng(0).integers(0, 255, (3000, 3000, 4), dtype=np.uint8)
sheet[:, :, 3] = 255
window.source_image = sheet
window.source_path = os.path.join(work, "noise.png")

with mock.patch.object(QMessageBox, "warning") as warning, \
        mock.patch.object(QMessageBox, "information") as information:
    window._execute_process()
    # 位置合わせした枚数を数える（閉じたあと、残りの差分まで処理していないか）
    aligned = []
    align = window.worker.aligner.align
    window.worker.aligner.align = lambda *args, **kwargs: aligned.append(1) or align(*args, **kwargs)
    app.processEvents()
    if how == "cancel_then_close":
        window._on_cancel()                  # 「キャンセル」を押して
    running = window.worker.isRunning()
    window.close()                           # その 1 枚が終わる前に、窓を閉じる
    print("running when closed:", running, flush=True)
    print("still running after close:", window.worker.isRunning(), flush=True)
    # 閉じたあとに、処理からの知らせ（「キャンセルされました」の警告など）が窓に届かない
    for _ in range(20):
        app.processEvents()
    print("dialogs after close:", warning.call_count + information.call_count, flush=True)
    print("pieces aligned:", len(aligned), flush=True)
    del window
    gc.collect()
    app.processEvents()
app.quit()
print("end", flush=True)
'''

# SimpleAligner 用: 大きな画像 3 枚の一括位置合わせを始め、（キャンセルして）すぐ窓を閉じる。
# SimpleAligner も、位置合わせを別のスレッド（AlignWorker）で行うようになったので、同じことを試す
CHILD_SIMPLE = r'''
import gc
import os
import sys
from unittest import mock

root, work, how = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, root)
os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton

import simple_aligner_app as module
from aligner import Aligner


def temporary_settings(organization, application):
    return QSettings(os.path.join(work, organization + "-" + application + ".ini"), QSettings.Format.IniFormat)


app = QApplication([])
with mock.patch.object(module, "QSettings", temporary_settings):
    window = module.SimpleAlignerWindow()

# 1 枚の位置合わせに時間がかかるよう、大きな画像にする
rng = np.random.default_rng(0)
window.base_image = rng.integers(0, 255, (1500, 1500, 3), dtype=np.uint8)
for i in range(3):
    item = module.ImageItem(os.path.join(work, "noise%d.png" % i))
    item.image = rng.integers(0, 255, (1500, 1500, 3), dtype=np.uint8)
    window.images.append(item)

# 位置合わせした枚数を数える（閉じたあと、残りの画像まで処理していないか）
aligned = []
align = Aligner.align
Aligner.align = lambda *args, **kwargs: aligned.append(1) or align(*args, **kwargs)

with mock.patch.object(QMessageBox, "warning") as warning, \
        mock.patch.object(QMessageBox, "information") as information:
    window._align_all()
    app.processEvents()
    if how == "cancel_then_close":
        window.progress.findChild(QPushButton).click()  # 「キャンセル」を押して
    running = window.worker.isRunning()
    window.close()                                      # その 1 枚が終わる前に、窓を閉じる
    print("running when closed:", running, flush=True)
    print("still running after close:", window.worker.isRunning(), flush=True)
    # 閉じたあとに、処理からの知らせ（「完了」「中止」の窓など）が窓に届かない
    for _ in range(20):
        app.processEvents()
    print("dialogs after close:", warning.call_count + information.call_count, flush=True)
    print("pieces aligned:", len(aligned), flush=True)
    del window
    gc.collect()
    app.processEvents()
app.quit()
print("end", flush=True)
'''


class CloseWhileAligningTest(unittest.TestCase):

    def close_while_aligning(self, which, how):
        with tempfile.TemporaryDirectory() as work:
            env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONIOENCODING="utf-8")
            if which == "simple_aligner_app":
                command = [sys.executable, "-B", "-c", CHILD_SIMPLE, str(ROOT), work, how]
            else:
                command = [sys.executable, "-B", "-c", CHILD, str(ROOT), work, which, how]
            done = subprocess.run(
                command,
                capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=300,
            )
        output = done.stdout + done.stderr
        # 閉じた時に、本当に処理中だったこと（そうでないと、何も試せていない）
        self.assertIn("running when closed: True", output)
        self.assertIn("still running after close: False", output)
        self.assertIn("dialogs after close: 0", output)
        self.assertIn("end", done.stdout)
        self.assertEqual(done.returncode, 0, f"終了コード {done.returncode & 0xFFFFFFFF:#x}\n{output}")
        # 閉じる時は、いま処理している 1 枚で止める（差分 3 枚を、最後まで処理しない）
        pieces = [line for line in done.stdout.splitlines() if line.startswith("pieces aligned:")]
        self.assertEqual(len(pieces), 1, output)
        self.assertLessEqual(int(pieces[0].split(":")[1]), 1, output)

    def test_parts_mixer_cancel_then_close(self):
        self.close_while_aligning("parts_mixer", "cancel_then_close")

    def test_mask_composer_cancel_then_close(self):
        self.close_while_aligning("mask_composer", "cancel_then_close")

    def test_simple_aligner_cancel_then_close(self):
        self.close_while_aligning("simple_aligner_app", "cancel_then_close")

    def test_parts_mixer_close_without_cancel(self):
        # 進捗の窓を経ずに閉じた時（タスクバーから閉じる など）も、閉じる側が止める合図を出す
        self.close_while_aligning("parts_mixer", "close")

    def test_mask_composer_close_without_cancel(self):
        self.close_while_aligning("mask_composer", "close")

    def test_simple_aligner_close_without_cancel(self):
        self.close_while_aligning("simple_aligner_app", "close")


class SliceAlignWorkerTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        import cv2_utils

        cls.app = QApplication.instance() or QApplication([])
        cls.sheet = cv2_utils.load_image_as_bgra(str(SAMPLE))

    def run_worker(self, worker):
        results, errors = [], []
        worker.completed.connect(results.append)
        worker.error.connect(errors.append)
        worker.start()
        deadline = time.time() + 120
        while worker.isRunning() and time.time() < deadline:
            self.app.processEvents()
            time.sleep(0.02)
        self.assertTrue(worker.wait(10_000), "処理が終わりませんでした")
        for _ in range(20):
            self.app.processEvents()
        return results, errors

    def test_finished_is_still_qthreads_own_signal(self):
        # 結果の知らせを finished と名付けると、QThread の「スレッドが終わった」合図を隠してしまう
        from align_workers import SliceAlignWorker

        self.assertNotIn("finished", SliceAlignWorker.__dict__)
        self.assertIn("completed", SliceAlignWorker.__dict__)

    def test_without_cancel_the_results_arrive(self):
        from align_workers import SliceAlignWorker

        results, errors = self.run_worker(SliceAlignWorker(self.sheet, 7, 2))
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 1)
        job_id, items = results[0]
        self.assertEqual((job_id, len(items)), (7, 4))

    def test_cancel_during_the_last_piece_is_not_ignored(self):
        from align_workers import SliceAlignWorker

        worker = SliceAlignWorker(self.sheet, 1, 2)
        align = worker.aligner.align
        calls = []

        def align_and_cancel_on_the_last_piece(*args, **kwargs):
            calls.append(1)
            if len(calls) == 3:  # 2x2 の差分は 3 枚。最後の 1 枚の処理中に「キャンセル」が押された
                worker.requestInterruption()
            return align(*args, **kwargs)

        worker.aligner.align = align_and_cancel_on_the_last_piece
        results, errors = self.run_worker(worker)
        self.assertEqual(len(calls), 3)
        self.assertEqual(results, [])
        self.assertEqual(errors, ["キャンセルされました"])

    def test_stop_and_wait_on_a_worker_that_is_not_running(self):
        from align_workers import SliceAlignWorker

        worker = SliceAlignWorker(self.sheet, 1, 2)
        worker.stop_and_wait()  # 一度も始めていなくても、何も起きずに戻る
        self.assertFalse(worker.isRunning())


if __name__ == "__main__":
    unittest.main()
