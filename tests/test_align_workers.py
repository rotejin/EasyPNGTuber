"""位置合わせのスレッドをまとめた align_workers を見張るテスト。

    uv run python -m unittest discover -s tests -v

- 前は SliceAlignWorker が Mask Composer の中にあり、Parts Mixer は別のツールのファイル
  （mask_composer.py）からそれを借りていた。SimpleAligner は、同じ止め方（stop_and_wait）と
  1 枚の合わせ方を、別に書いていた。今はどれも align_workers にあり、どのツールも同じ計算で合わせる。
- 窓を閉じる時の止め方（別のプロセスで本物の窓を閉じる）は tests/test_close_while_aligning.py、
  SimpleAligner の窓との受け渡しは tests/test_simple_aligner_worker.py で見張る。

画面は出しません。
"""
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from test_parts_mixer import SAMPLE  # noqa: E402


def setUpModule():
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])


class StoppableWorkerTest(unittest.TestCase):

    def test_every_result_signal_is_a_signal_of_the_worker(self):
        # stop_and_wait は、RESULT_SIGNALS に並べた名前のシグナルを外す。名前を変えた時に、ここも直すこと
        from PySide6.QtCore import Signal

        from align_workers import AlignWorker, SliceAlignWorker

        for worker_class in (SliceAlignWorker, AlignWorker):
            with self.subTest(worker_class.__name__):
                self.assertTrue(worker_class.RESULT_SIGNALS)
                for name in worker_class.RESULT_SIGNALS:
                    self.assertIsInstance(worker_class.__dict__.get(name), Signal, name)
                # QThread がもともと持つ「スレッドが終わった」合図を、結果の知らせで隠さない
                self.assertNotIn("finished", worker_class.__dict__)

    def test_stop_and_wait_stops_the_thread_and_disconnects_the_results(self):
        from PySide6.QtCore import Signal
        from PySide6.QtWidgets import QApplication

        from align_workers import StoppableWorker

        class Ticker(StoppableWorker):
            tick = Signal(int)
            RESULT_SIGNALS = ("tick",)

            def run(self):
                count = 0
                while not self.isInterruptionRequested():
                    count += 1
                    self.tick.emit(count)
                    time.sleep(0.005)
                self.stopped_by_request = True

        worker = Ticker()
        ticks = []
        worker.tick.connect(ticks.append)
        worker.start()
        deadline = time.time() + 10
        while not ticks and time.time() < deadline:
            QApplication.processEvents()
            time.sleep(0.005)
        self.assertTrue(ticks, "スレッドが動き出さない")

        worker.stop_and_wait()
        self.assertFalse(worker.isRunning())
        self.assertTrue(getattr(worker, "stopped_by_request", False), "止める合図で止まっていない")
        QApplication.processEvents()  # 外す前に送られていた知らせは、ここで届くことがある
        received = len(ticks)
        worker.tick.emit(-1)  # 外したので、もう窓には届かない
        self.assertEqual(len(ticks), received)
        worker.stop_and_wait()  # 止まったあとに呼んでも、何も起きずに戻る


class PartsMixerDependencyTest(unittest.TestCase):

    def test_parts_mixer_does_not_load_the_mask_composer_tool(self):
        # 前は、Parts Mixer がスレッドを借りるために、Mask Composer のファイル全部を読み込んでいた
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); import parts_mixer; "
            "print('mask_composer' in sys.modules, 'align_workers' in sys.modules)"
        )
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONIOENCODING="utf-8")
        result = subprocess.run(
            [sys.executable, "-B", "-c", code, str(ROOT)],
            capture_output=True, text=True, encoding="utf-8", env=env, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split()[-2:], ["False", "True"], result.stdout)


class SliceImageTest(unittest.TestCase):

    def test_pieces_are_in_reading_order_and_the_last_row_and_column_keep_the_rest(self):
        from align_workers import slice_image_nxn

        image = np.arange(7 * 5).reshape(7, 5).astype(np.uint8)  # 高さ 7・幅 5（2 で割り切れない）
        pieces = slice_image_nxn(image, 2)
        self.assertEqual([piece.shape for piece in pieces], [(3, 2), (3, 3), (4, 2), (4, 3)])
        self.assertTrue(np.array_equal(pieces[0], image[:3, :2]))
        self.assertTrue(np.array_equal(pieces[1], image[:3, 2:]))
        self.assertTrue(np.array_equal(pieces[2], image[3:, :2]))
        self.assertTrue(np.array_equal(pieces[3], image[3:, 2:]))
        pieces[0][0, 0] = 255
        self.assertEqual(image[0, 0], 0, "分けたコマが、元の画像とつながっている")


class SameAlignmentInEveryToolTest(unittest.TestCase):

    def test_slice_worker_aligns_each_piece_with_align_to_base(self):
        # Mask Composer・Parts Mixer（SliceAlignWorker）と SimpleAligner（AlignWorker）は、
        # 同じ align_to_base で合わせる（前は、同じ計算を 2 か所に書いていた）
        import cv2_utils
        from aligner import AlignConfig, Aligner
        from align_workers import SliceAlignWorker, align_to_base, slice_image_nxn

        sheet = cv2_utils.load_image_as_bgra(str(SAMPLE))
        worker = SliceAlignWorker(sheet, 1, 2)
        results = []
        worker.completed.connect(results.append)
        worker.run()  # このスレッドで、そのまま走らせる
        items = results[0][1]

        pieces = slice_image_nxn(sheet, 2)
        aligner = Aligner(AlignConfig())
        for item, piece in zip(items[1:], pieces[1:]):
            with self.subTest(item.index):
                outcome = align_to_base(aligner, pieces[0], piece)
                self.assertTrue(np.array_equal(item.aligned_image, outcome.aligned_image))
                self.assertTrue(np.array_equal(item.valid_mask, outcome.valid_mask))
                self.assertEqual((item.alignment_success, item.alignment_score), (outcome.success, outcome.score))


if __name__ == "__main__":
    unittest.main()
