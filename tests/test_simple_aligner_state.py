"""SimpleAligner の状態のずれを見張るテスト。

    uv run python -m unittest discover -s tests -v

- ベースを替えても、前のベースで位置合わせした結果と、位置合わせ領域（ROI）が残っていた。
  一括保存すると、新しいベースと前のベースに合わせた差分が混ざって出た。
- 「低スコアのみ再試行」の後、選んでいる画像のプレビューが、前の絵のままだった。
- ベースを読んで画面に合わせたあと、倍率の表示が前の値のままだった。
- ROI の「小さすぎる」の確認を、画像の端で切る前にしていた（端の外まで引くと 50px 未満が通り、
  左上の外から引き始めると、領域がずれた）。
- 「要調整」の数が、「低スコアのみ再試行」の対象と違う基準だった。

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

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import cv2_utils  # noqa: E402
from test_parts_mixer import SAMPLE  # noqa: E402
from test_saving import open_window  # noqa: E402


def setUpModule():
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])


def wait_for_alignment(window, seconds=120):
    """位置合わせ（別のスレッド）が終わって、結果が窓に届くまで、Qt のイベントを回す。"""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    deadline = time.time() + seconds
    while window.align_job is not None and time.time() < deadline:
        app.processEvents()
        time.sleep(0.005)
    assert window.align_job is None, "位置合わせが終わりませんでした"


class SimpleAlignerStateTest(unittest.TestCase):

    def setUp(self):
        import simple_aligner_app

        self.module = simple_aligner_app
        self.window = open_window(self, simple_aligner_app, "SimpleAlignerWindow")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

        # サンプルの 4 コマ（1 コマ 403x722）を、別々の画像にする
        sheet = cv2_utils.load_image_as_bgra(str(SAMPLE))
        h, w = sheet.shape[0] // 2, sheet.shape[1] // 2
        self.size = (h, w)
        self.paths = []
        for i, (r, c) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            path = str(self.folder / f"piece{i}.png")
            cv2_utils.save_image(path, sheet[r * h:(r + 1) * h, c * w:(c + 1) * w])
            self.paths.append(path)
        self.small = str(self.folder / "small.png")
        cv2_utils.save_image(self.small, cv2.resize(sheet[:h, :w], (w // 2, h // 2)))

        self.open_base(self.paths[0])
        with mock.patch.object(self.module.QFileDialog, "getOpenFileNames", return_value=(self.paths[1:3], "")):
            self.window._add_images()
        self.assertEqual(len(self.window.images), 2)

    def open_base(self, path):
        with mock.patch.object(self.module.QFileDialog, "getOpenFileName", return_value=(path, "")), \
                mock.patch.object(self.module.QMessageBox, "warning") as warning:
            self.window._load_base_image()
        warning.assert_not_called()

    def align_all(self):
        with mock.patch.object(self.module.QMessageBox, "information"):
            self.window._align_all()
            wait_for_alignment(self.window)
        self.assertTrue(all(item.aligned_image is not None for item in self.window.images))

    def test_changing_the_base_clears_the_old_results(self):
        self.align_all()
        self.open_base(self.paths[3])
        window = self.window
        self.assertTrue(all(item.aligned_image is None for item in window.images))
        self.assertTrue(all(not item.alignment_success for item in window.images))
        texts = [window.image_list.item(i).text() for i in range(window.image_list.count())]
        self.assertTrue(all(text.startswith("○") for text in texts), texts)  # 「未実行」の印
        self.assertIn("未実行: 0/2", window.lbl_status_summary.text())
        self.assertIn("やり直して", window.statusBar().currentMessage())

    def test_reopening_the_same_base_keeps_the_results(self):
        # 同じ画像を開き直しただけなら、座標の基準は変わらないので、結果も領域も残す
        # （Codex のレビューの指摘。別の名前の写しでも、中身が同じなら同じ扱い）
        import shutil

        self.align_all()
        self.window._on_roi_selected(10, 20, 200, 300)
        results = [item.aligned_image for item in self.window.images]
        copy = str(self.folder / "same_as_piece0.png")
        shutil.copyfile(self.paths[0], copy)
        for path in (self.paths[0], copy):
            self.open_base(path)
            kept = [item.aligned_image is result for item, result in zip(self.window.images, results)]
            self.assertEqual(kept, [True, True], "位置合わせの結果が消えた")
            self.assertEqual(self.window.roi, (10, 20, 200, 300))
            self.assertEqual(self.window.lbl_base.text(), Path(path).name)
        texts = [self.window.image_list.item(i).text() for i in range(self.window.image_list.count())]
        self.assertTrue(all(text.startswith("✓") for text in texts), texts)

    def test_saving_after_changing_the_base_does_not_mix_old_results(self):
        self.align_all()
        self.open_base(self.paths[3])
        with tempfile.TemporaryDirectory() as out, \
                mock.patch.object(self.module.QFileDialog, "getExistingDirectory", return_value=out), \
                mock.patch.object(self.module.QMessageBox, "information"), \
                mock.patch.object(self.module.QMessageBox, "warning") as warning:
            self.window._save_all()
            self.assertEqual(os.listdir(out), [])
        warning.assert_called_once()
        self.assertIn("位置合わせ済みの画像がありません", warning.call_args.args[2])

    def test_the_roi_is_kept_for_a_base_of_the_same_size(self):
        self.window._on_roi_selected(10, 20, 200, 300)
        self.open_base(self.paths[3])
        self.assertEqual(self.window.roi, (10, 20, 200, 300))

    def test_the_roi_is_cleared_for_a_base_of_another_size(self):
        self.window._on_roi_selected(150, 400, 200, 300)  # 小さいベース（201x361）の外にはみ出す領域
        self.open_base(self.small)
        self.assertIsNone(self.window.roi)
        self.assertEqual(self.window.lbl_roi.text(), "未設定（全体）")
        self.window.current_index = 0
        with mock.patch.object(self.module.QMessageBox, "warning"):
            self.window._align_current()
            wait_for_alignment(self.window)
        self.assertIsNotNone(self.window.images[0].aligned_image)
        self.assertNotEqual(self.window.images[0].alignment_error, "ORB特徴点検出失敗")

    def test_the_zoom_label_shows_the_fitted_scale(self):
        window = self.window
        self.assertLess(window.preview.scale, 1.0)  # 画面に合わせて縮めた
        self.assertEqual(window.lbl_zoom.text(), f"{int(window.preview.scale * 100)}%")

    def test_retrying_low_scores_redraws_the_preview(self):
        window = self.window
        self.align_all()
        window.image_list.setCurrentRow(0)
        item = window.images[0]
        # 低スコアだった、という状態にする（ずれた絵が重ねて見えている）
        item.aligned_image = np.roll(item.aligned_image, 40, axis=1)
        item.alignment_success, item.alignment_score = False, 0.1
        window.preview.set_overlay_image(item.aligned_image)
        stale = window.preview.overlay_image
        with mock.patch.object(self.module.QMessageBox, "information"):
            window._align_low_score_only()
            wait_for_alignment(window)
        self.assertTrue(item.alignment_success)
        self.assertIsNot(window.preview.overlay_image, stale, "プレビューが、再試行の前の絵のまま")
        self.assertIs(window.preview.overlay_image, item.aligned_image)

    def test_a_roi_dragged_from_outside_the_top_left_corner(self):
        self.window._on_roi_selected(-30, -20, 130, 120)  # 画像の外 (-30, -20) から (100, 100) まで
        self.assertEqual(self.window.roi, (0, 0, 100, 100))

    def test_a_roi_that_is_too_small_inside_the_image_is_refused(self):
        h, w = self.size
        self.window._on_roi_selected(10, 20, 200, 300)
        with mock.patch.object(self.module.QMessageBox, "warning") as warning:
            self.window._on_roi_selected(w - 23, 10, 60, 60)  # 画像の中は 23x60 だけ
        warning.assert_called_once()
        self.assertIn("23x60", warning.call_args.args[2])
        self.assertEqual(self.window.roi, (10, 20, 200, 300))  # 前の領域のまま

    def test_the_needs_adjustment_count_matches_the_retry_list(self):
        window = self.window
        self.align_all()
        window.spin_retry_threshold.setValue(0.3)
        first, second = window.images
        first.alignment_success, first.alignment_score = False, 0.5   # 失敗（スコアはしきい値より上）
        second.alignment_success, second.alignment_score = True, 0.9
        window._update_status_summary()
        issues = window._collect_issue_indices(0.3)
        self.assertEqual(issues, [0])
        self.assertIn(f"要調整: {len(issues)}", window.lbl_status_summary.text())


if __name__ == "__main__":
    unittest.main()
