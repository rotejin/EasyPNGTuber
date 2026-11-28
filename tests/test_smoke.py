"""動作の確かめ（依存パッケージを更新したときに、壊れていないかを見る）。

    uv run python -m unittest discover -s tests -v

画面は出しません（Qt の offscreen）。各ツールの設定（QSettings）は、テストの間だけ
一時フォルダの INI ファイルに差し替えるので、ふだん使っている設定（Windows では
レジストリ）は読みも書きもしません。
"""
import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from aligner import Aligner  # noqa: E402
from compositor import Compositor  # noqa: E402
import cv2_utils  # noqa: E402

SAMPLE = ROOT / "sample" / "tomari_sample.png"


def quadrants(sheet):
    """2x2 の表情シートを、左上・右上・左下・右下の 4 枚に分ける。"""
    height, width = sheet.shape[:2]
    h, w = height // 2, width // 2
    return [sheet[0:h, 0:w], sheet[0:h, w:w * 2], sheet[h:h * 2, 0:w], sheet[h:h * 2, w:w * 2]]


class EngineTest(unittest.TestCase):
    """位置合わせ・合成・画像の読み書き（画面なし）。"""

    @classmethod
    def setUpClass(cls):
        cls.sheet = cv2_utils.load_image(str(SAMPLE))
        assert cls.sheet is not None, "サンプル画像が読めません"

    def test_sample_is_loaded(self):
        self.assertEqual(self.sheet.ndim, 3)
        self.assertGreater(self.sheet.shape[0], 100)
        self.assertGreater(self.sheet.shape[1], 100)

    def test_align_sample_sheet(self):
        base, *others = quadrants(self.sheet)
        aligner = Aligner()
        masks = []
        for target in others:
            result = aligner.align(base, target)
            self.assertTrue(result["success"], result.get("error_message"))
            self.assertEqual(result["matrix"].shape, (2, 3))
            self.assertEqual(result["method"], "ORB")
            moved, valid = aligner.apply_transform_with_mask(target, result["matrix"])
            self.assertEqual(moved.shape, target.shape)
            self.assertEqual(valid.shape, target.shape[:2])
            masks.append(valid)
        rect = cv2_utils.compute_common_valid_rect(masks, margin=0)
        self.assertIsNotNone(rect)
        cropped = cv2_utils.crop_image(base, rect)
        self.assertEqual(cropped.shape[:2], (rect[3], rect[2]))

    def test_align_recovers_a_known_shift(self):
        base = quadrants(self.sheet)[0]
        shift = np.float32([[1, 0, 6], [0, 1, -4]])
        size = (base.shape[1], base.shape[0])
        target = cv2.warpAffine(base, shift, size)
        result = Aligner().align(base, target)
        self.assertTrue(result["success"], result.get("error_message"))
        # target -> base の変換なので、ずらした量の逆が出る
        self.assertAlmostEqual(float(result["matrix"][0, 2]), -6.0, delta=1.0)
        self.assertAlmostEqual(float(result["matrix"][1, 2]), 4.0, delta=1.0)

    def test_align_with_a_base_mask(self):
        base, _, eyes_closed, _ = quadrants(self.sheet)
        mask = np.zeros(base.shape[:2], dtype=np.uint8)
        mask[100:400, 60:340] = 255
        result = Aligner().align(base, eyes_closed, base_mask=mask)
        self.assertTrue(result["success"], result.get("error_message"))

    def test_align_reports_failure_instead_of_raising(self):
        base = quadrants(self.sheet)[0]
        blank = np.full_like(base, 255)
        result = Aligner().align(base, blank)
        self.assertFalse(result["success"])
        self.assertIsNone(result["matrix"])
        self.assertTrue(result["error_message"])

    def test_feather_mask(self):
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[16:48, 16:48] = 255
        feathered = Compositor().feather_mask(mask, 5)
        self.assertEqual(feathered.shape[:2], mask.shape)

    def test_save_and_load_with_japanese_path(self):
        image = quadrants(self.sheet)[0]
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "日本語のフォルダ", "保存の確かめ.png")
            self.assertTrue(cv2_utils.save_image(path, image))
            loaded = cv2_utils.load_image(path)
            self.assertIsNotNone(loaded)
            self.assertTrue(np.array_equal(loaded, image))

    def test_load_missing_file_returns_none(self):
        self.assertIsNone(cv2_utils.load_image(str(ROOT / "sample" / "no_such_file.png")))

    def test_qimage_round_trip(self):
        image = quadrants(self.sheet)[0]
        qimage = cv2_utils.convert_to_qimage(image)
        self.assertEqual((qimage.width(), qimage.height()), (image.shape[1], image.shape[0]))


class WindowTest(unittest.TestCase):
    """4 つのツールの窓が、エラーなく作れる。"""

    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.settings_folder = tempfile.TemporaryDirectory()
        cls.app = QApplication.instance() or QApplication([])

    @classmethod
    def tearDownClass(cls):
        cls.settings_folder.cleanup()

    def temporary_settings(self, organization, application):
        """QSettings("組織", "アプリ") の代わり。一時フォルダの INI ファイルを使う。

        QSettings("組織", "アプリ") は、いつも OS の決まった場所（Windows ではレジストリ）を
        使い、QSettings.setDefaultFormat() では変えられない。そのため、ツールの側の
        QSettings を、この関数に差し替える。
        """
        from PySide6.QtCore import QSettings

        path = os.path.join(self.settings_folder.name, organization + "-" + application + ".ini")
        return QSettings(path, QSettings.Format.IniFormat)

    def open_and_close(self, module_name, class_name):
        from PySide6.QtCore import QSettings

        module = importlib.import_module(module_name)
        uses_settings = hasattr(module, "QSettings")
        with mock.patch.object(module, "QSettings", self.temporary_settings, create=True):
            window = getattr(module, class_name)()
            if uses_settings:
                # ふだんの設定に触っていないことを、保存先で確かめる
                self.assertEqual(window.settings.format(), QSettings.Format.IniFormat)
                folder = os.path.normcase(os.path.realpath(self.settings_folder.name))
                saved_to = os.path.normcase(os.path.realpath(window.settings.fileName()))
                self.assertTrue(saved_to.startswith(folder + os.sep), saved_to)
            window.show()
            self.app.processEvents()
            window.close()
            self.app.processEvents()
            if uses_settings:
                window.settings.sync()
                self.assertTrue(os.path.isfile(window.settings.fileName()))

    def test_grid_tiler(self):
        self.open_and_close("grid_tiler", "GridTilerWindow")

    def test_parts_mixer(self):
        self.open_and_close("parts_mixer", "PartsMixerWindow")

    def test_mask_composer(self):
        self.open_and_close("mask_composer", "MaskComposerWindow")

    def test_simple_aligner(self):
        self.open_and_close("simple_aligner_app", "SimpleAlignerWindow")


if __name__ == "__main__":
    unittest.main()
