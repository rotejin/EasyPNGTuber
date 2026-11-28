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


class PartsMixerTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        import parts_mixer

        cls.parts_mixer = parts_mixer
        cls.settings_folder = tempfile.TemporaryDirectory()
        cls.app = QApplication.instance() or QApplication([])

        def temporary_settings(organization, application):
            path = os.path.join(cls.settings_folder.name, organization + "-" + application + ".ini")
            return QSettings(path, QSettings.Format.IniFormat)

        cls.patch = mock.patch.object(parts_mixer, "QSettings", temporary_settings)
        cls.patch.start()

        cls.window = parts_mixer.PartsMixerWindow()
        assert cls.window.settings.format() == QSettings.Format.IniFormat
        cls.window._load_image(str(SAMPLE))
        cls.window._execute_process()
        deadline = time.time() + 120
        while not cls.window.items and time.time() < deadline:
            cls.app.processEvents()
            time.sleep(0.02)
        for _ in range(20):
            cls.app.processEvents()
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
        cls.window.close()
        cls.app.processEvents()
        cls.patch.stop()
        cls.settings_folder.cleanup()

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


if __name__ == "__main__":
    unittest.main()
