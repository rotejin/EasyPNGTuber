"""保存の安全を見張るテスト（上書きの確認・個別保存のトリミング・保存の失敗の知らせ）。

    uv run python -m unittest discover -s tests -v

- SimpleAligner・Mask Composer の一括保存は、既にあるファイルを、確かめずに上書きしていた。
  SimpleAligner の名前は「<ベース名>_NN.png」で、保存先の初期値はベース画像のフォルダなので、
  同じ形の名前の入力画像（いま読み込んでいる元の画像）を、別の画像で上書きし得た。
- 個別保存のトリミングは、対象の 1〜2 枚だけで範囲を決めていて、一括保存と大きさがずれた
  （README の「全出力で同一矩形」と食い違っていた）。
- Parts Mixer の一括保存は、失敗しても 1 枚ごとにエラーの窓を出したあと、「完了」と出していた。
- 保存は保存先へじかに書いていたので、上書きを認めたあとで（容量不足などで）失敗すると、
  前のファイルが途中で切れた物になっていた。
- Parts Mixer は、描いた直後（プレビューの作り直しを待っている間）の保存で、待っている作り直しを
  先に済ませていなかった（Mask Composer は済ませる）。

画面は出しません。設定（QSettings）は、一時フォルダの INI ファイルに差し替えます。
"""
import errno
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

import numpy as np  # noqa: E402

import cv2_utils  # noqa: E402
from test_parts_mixer import (  # noqa: E402
    MOUTH_AREA, SAMPLE, changed, collect_garbage_now, processed_window, stroke, wait_until_processed,
)

YES = None  # QMessageBox.StandardButton.Yes（Qt を読み込んでから入れる）
NO = None


def setUpModule():
    global YES, NO
    from PySide6.QtWidgets import QApplication, QMessageBox

    QApplication.instance() or QApplication([])
    YES, NO = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No


def open_window(test, module, window_class):
    """設定を一時フォルダの INI に差し替えて、ツールの窓を作る。後始末は test に登録する。"""
    from PySide6.QtCore import QSettings

    folder = tempfile.TemporaryDirectory()
    test.addCleanup(folder.cleanup)

    def temporary_settings(organization, application):
        return QSettings(os.path.join(folder.name, organization + "-" + application + ".ini"), QSettings.Format.IniFormat)

    with mock.patch.object(module, "QSettings", temporary_settings):
        window = getattr(module, window_class)()
    assert window.settings.format() == QSettings.Format.IniFormat
    test.addCleanup(collect_garbage_now)  # 捨てた窓を、閉じたあと すぐ片付ける（理由は collect_garbage_now）
    test.addCleanup(window.close)
    return window


def open_processed_window(cls, module, window_class):
    """サンプルを読み込んで「分割＆位置合わせ」まで済ませた窓（クラスで 1 つ）。"""
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    cls.app = QApplication.instance()
    cls.settings_folder = tempfile.TemporaryDirectory()
    cls.addClassCleanup(cls.settings_folder.cleanup)  # setUpClass が途中で失敗しても消す

    def temporary_settings(organization, application):
        path = os.path.join(cls.settings_folder.name, organization + "-" + application + ".ini")
        return QSettings(path, QSettings.Format.IniFormat)

    cls.patch = mock.patch.object(module, "QSettings", temporary_settings)
    cls.patch.start()
    cls.addClassCleanup(cls.patch.stop)  # setUpClass が途中で失敗しても、差し替えを戻す
    cls.window = getattr(module, window_class)()
    assert cls.window.settings.format() == QSettings.Format.IniFormat
    cls.window._load_image(str(SAMPLE))
    cls.window._execute_process()
    wait_until_processed(cls.window, cls.app)
    assert cls.window.items, "位置合わせが終わりませんでした"


def close_processed_window(cls):
    wait_until_processed(cls.window, cls.app)
    cls.window.close()
    cls.app.processEvents()


def image(seed, height=60, width=80):
    """不透明な BGRA の乱数の画像。"""
    picture = np.random.default_rng(seed).integers(0, 256, (height, width, 4), dtype=np.uint8)
    picture[:, :, 3] = 255
    return picture


class SimpleAlignerSaveTest(unittest.TestCase):

    def setUp(self):
        import simple_aligner_app

        self.module = simple_aligner_app
        self.window = open_window(self, simple_aligner_app, "SimpleAlignerWindow")
        self.window.check_auto_trim.setChecked(False)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

        # 入力: tomari.png（ベース）と、同じフォルダの tomari_01.png・tomari_02.png（差分）。
        # 差分は 02 → 01 の順に読み込んだ。一括保存の名前は読み込んだ順の番号なので、
        # tomari_01.png には「tomari_02.png を位置合わせした絵」が入る
        self.base_path = self.folder / "tomari.png"
        cv2_utils.save_image(str(self.base_path), image(0))
        self.window.base_image = cv2_utils.load_image(str(self.base_path))
        self.window.base_path = str(self.base_path)
        for name, seed in (("tomari_02.png", 2), ("tomari_01.png", 1)):
            path = self.folder / name
            cv2_utils.save_image(str(path), image(seed))
            item = simple_aligner_app.ImageItem(str(path))
            item.image = cv2_utils.load_image(str(path))
            item.aligned_image = item.image.copy()
            item.aligned_valid_mask = np.full(item.image.shape[:2], 255, np.uint8)
            item.alignment_success = True
            item.alignment_score = 1.0
            self.window.images.append(item)
        self.originals = {p.name: p.read_bytes() for p in self.folder.iterdir()}

    def save_all(self, folder, answer=None):
        module = self.module
        with mock.patch.object(module.QFileDialog, "getExistingDirectory", return_value=str(folder)), \
                mock.patch.object(module.QMessageBox, "question", return_value=answer) as question, \
                mock.patch.object(module.QMessageBox, "information") as information, \
                mock.patch.object(module.QMessageBox, "warning") as warning:
            self.window._save_all()
        warning.assert_not_called()
        return question, information

    def test_saving_into_the_input_folder_asks_and_names_the_originals(self):
        question, information = self.save_all(self.folder, NO)
        question.assert_called_once()
        message = question.call_args.args[2]
        self.assertIn("tomari_01.png", message)
        self.assertIn("tomari_02.png", message)
        self.assertIn("元の画像", message)
        information.assert_not_called()
        # 「いいえ」なら、元の画像はそのまま。何も作らない
        self.assertEqual({p.name: p.read_bytes() for p in self.folder.iterdir()}, self.originals)

    def test_yes_overwrites(self):
        question, information = self.save_all(self.folder, YES)
        question.assert_called_once()
        information.assert_called_once()
        self.assertTrue((self.folder / "tomari_00.png").exists())
        saved = cv2_utils.load_image(str(self.folder / "tomari_01.png"))
        self.assertTrue(np.array_equal(saved, self.window.images[0].aligned_image))  # tomari_02 の絵

    def test_saving_into_an_empty_folder_does_not_ask(self):
        with tempfile.TemporaryDirectory() as out:
            question, information = self.save_all(out)
            question.assert_not_called()
            information.assert_called_once()
            self.assertEqual(sorted(os.listdir(out)), ["tomari_00.png", "tomari_01.png", "tomari_02.png"])

    def test_earlier_outputs_are_not_called_originals(self):
        with tempfile.TemporaryDirectory() as out:
            Path(out, "tomari_00.png").write_bytes(b"earlier output")
            question, _ = self.save_all(out, NO)
            question.assert_called_once()
            message = question.call_args.args[2]
            self.assertIn("tomari_00.png", message)
            self.assertNotIn("元の画像", message)
            self.assertEqual(Path(out, "tomari_00.png").read_bytes(), b"earlier output")

    def test_saving_one_image_uses_the_same_trim_as_saving_all(self):
        module = self.module
        window = self.window
        window.check_auto_trim.setChecked(True)
        window.spin_trim_margin.setValue(0)
        window.images[0].aligned_valid_mask[:, :10] = 0   # 左の 10 列が欠けた差分
        window.images[1].aligned_valid_mask[:6, :] = 0    # 上の 6 行が欠けた差分
        window.current_index = 1
        with tempfile.TemporaryDirectory() as out:
            one = os.path.join(out, "one.png")
            with mock.patch.object(module.QFileDialog, "getSaveFileName", return_value=(one, "")), \
                    mock.patch.object(module.QMessageBox, "information"), \
                    mock.patch.object(module.QMessageBox, "warning") as warning:
                window._save_current()
            warning.assert_not_called()
            self.save_all(out)
            sizes = {name: cv2_utils.load_image(os.path.join(out, name)).shape[:2]
                     for name in ("one.png", "tomari_00.png", "tomari_01.png", "tomari_02.png")}
        self.assertEqual(set(sizes.values()), {(60 - 6, 80 - 10)}, sizes)


class MaskComposerSaveTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import mask_composer

        cls.module = mask_composer
        open_processed_window(cls, mask_composer, "MaskComposerWindow")

    @classmethod
    def tearDownClass(cls):
        close_processed_window(cls)

    def save_all(self, folder, answer=None):
        module = self.module
        with mock.patch.object(module.QFileDialog, "getExistingDirectory", return_value=str(folder)), \
                mock.patch.object(module.QMessageBox, "question", return_value=answer) as question, \
                mock.patch.object(module.QMessageBox, "information") as information, \
                mock.patch.object(module.QMessageBox, "warning") as warning:
            self.window._save_all()
        warning.assert_not_called()
        return question, information

    def test_saving_all_again_asks_before_overwriting(self):
        self.window.check_auto_trim.setChecked(False)
        with tempfile.TemporaryDirectory() as out:
            question, information = self.save_all(out)
            question.assert_not_called()
            information.assert_called_once()
            names = sorted(os.listdir(out))
            self.assertEqual(len(names), 4)  # ベース 1 枚 + 合成 3 枚
            base_file = Path(out, names[0])
            base_file.write_bytes(b"keep me")

            question, information = self.save_all(out, NO)
            question.assert_called_once()
            self.assertIn(base_file.name, question.call_args.args[2])
            information.assert_not_called()
            self.assertEqual(base_file.read_bytes(), b"keep me")

            question, information = self.save_all(out, YES)
            question.assert_called_once()
            information.assert_called_once()
            self.assertIsNotNone(cv2_utils.load_image(str(base_file)))

    def test_saving_this_tab_uses_the_same_trim_as_saving_all(self):
        module = self.module
        window = self.window
        window.check_auto_trim.setChecked(True)
        window.spin_trim_margin.setValue(0)
        masks = [item.valid_mask for item in window.items]
        self.addCleanup(lambda: [setattr(item, "valid_mask", m) for item, m in zip(window.items, masks)])
        window.items[1].valid_mask = masks[1].copy()
        window.items[1].valid_mask[:, :10] = 0   # 左の 10 列が欠けた差分
        window.items[2].valid_mask = masks[2].copy()
        window.items[2].valid_mask[:6, :] = 0    # 上の 6 行が欠けた差分
        height, width = window.items[0].aligned_image.shape[:2]

        with tempfile.TemporaryDirectory() as out:
            for tab in (0, 1):  # ベースのタブと、差分1 のタブ
                window.tab_preview.setCurrentIndex(tab)
                path = os.path.join(out, f"tab{tab}.png")
                with mock.patch.object(module.QFileDialog, "getSaveFileName", return_value=(path, "")), \
                        mock.patch.object(module.QMessageBox, "information"), \
                        mock.patch.object(module.QMessageBox, "warning") as warning:
                    window._save_current()
                warning.assert_not_called()
            self.save_all(out)
            sizes = {name: cv2_utils.load_image(os.path.join(out, name)).shape[:2] for name in os.listdir(out)}
        self.assertEqual(len(sizes), 6)
        self.assertEqual(set(sizes.values()), {(height - 6, width - 10)}, sizes)


class PartsMixerSaveFailureTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import parts_mixer

        cls.module = parts_mixer
        open_processed_window(cls, parts_mixer, "PartsMixerWindow")
        cls.window.eye_canvas.mask[175:252, 95:300] = 255
        cls.window._do_update_previews()
        cls.window.check_auto_trim.setChecked(False)

    @classmethod
    def tearDownClass(cls):
        close_processed_window(cls)

    def save_all(self, fails):
        module = self.module
        save_image = module.save_image

        def failing_save(path, picture):
            return False if fails(os.path.basename(path)) else save_image(path, picture)

        with tempfile.TemporaryDirectory() as out, \
                mock.patch.object(module.QFileDialog, "getExistingDirectory", return_value=out), \
                mock.patch.object(module, "save_image", failing_save), \
                mock.patch.object(module.QMessageBox, "information") as information, \
                mock.patch.object(module.QMessageBox, "warning") as warning:
            self.window._save_all()
        return warning, information

    def test_some_failures_are_reported_once_and_not_as_done(self):
        warning, information = self.save_all(lambda name: "eyeON" in name)
        warning.assert_called_once()
        message = warning.call_args.args[2]
        self.assertIn("2 枚の画像を保存しましたが", message)
        self.assertIn("tomari_sample_eyeON_mouthOFF.png", message)
        self.assertIn("tomari_sample_eyeON_mouthON.png", message)
        information.assert_not_called()

    def test_when_nothing_is_saved_it_does_not_say_done(self):
        warning, information = self.save_all(lambda name: True)
        warning.assert_called_once()
        self.assertTrue(warning.call_args.args[2].startswith("画像を保存できませんでした"))
        information.assert_not_called()

    def test_without_failures_it_says_done(self):
        warning, information = self.save_all(lambda name: False)
        warning.assert_not_called()
        information.assert_called_once()
        self.assertIn("4 枚の画像を保存しました", information.call_args.args[2])


class SaveImageKeepsTheOldFileTest(unittest.TestCase):
    """保存の途中で失敗しても、前からあるファイルを壊さない（一時ファイルに書いてから置き換える）。"""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder / "上書きの確かめ.png"
        self.path.write_bytes(b"old picture")
        self.picture = image(5)

    def leftovers(self):
        """保存先のフォルダに残った、保存先のファイル以外の物（一時ファイルなど）"""
        return sorted(p.name for p in self.folder.iterdir() if p.name != self.path.name)

    def test_overwriting_replaces_the_file(self):
        self.assertTrue(cv2_utils.save_image(str(self.path), self.picture))
        self.assertTrue(np.array_equal(cv2_utils.load_image(str(self.path)), self.picture))
        self.assertEqual(self.leftovers(), [])

    def test_the_encoded_image_is_written_without_a_copy(self):
        # tobytes() で写しを作ると、大きな画像では保存の時のメモリが、出力の大きさの分だけ増える（Codex の指摘）
        written = []
        real_write = cv2_utils._write_file_replacing

        def capture(path, data):
            written.append(data)
            real_write(path, data)

        with mock.patch.object(cv2_utils, "_write_file_replacing", capture):
            self.assertTrue(cv2_utils.save_image(str(self.path), self.picture))
        self.assertIsInstance(written[0], memoryview)
        self.assertIsInstance(written[0].obj, np.ndarray)  # cv2.imencode の配列を、そのまま見ている
        self.assertTrue(np.array_equal(cv2_utils.load_image(str(self.path)), self.picture))
        self.assertEqual(self.leftovers(), [])

    def test_a_failed_write_keeps_the_old_file(self):
        def disk_full(_):
            raise OSError(errno.ENOSPC, "No space left on device")

        with mock.patch.object(cv2_utils.os, "fsync", disk_full):
            self.assertFalse(cv2_utils.save_image(str(self.path), self.picture))
        self.assertEqual(self.path.read_bytes(), b"old picture")
        self.assertEqual(self.leftovers(), [], "一時ファイルが残った")

    def test_when_the_file_cannot_be_replaced_the_old_file_is_kept(self):
        with mock.patch.object(cv2_utils.os, "replace", side_effect=PermissionError(13, "in use")) as replace, \
                mock.patch.object(cv2_utils.time, "sleep"):
            self.assertFalse(cv2_utils.save_image(str(self.path), self.picture))
        self.assertEqual(replace.call_count, 5)  # 一瞬だけ使われている時のために、何回か試してから諦める
        self.assertEqual(self.path.read_bytes(), b"old picture")
        self.assertEqual(self.leftovers(), [], "一時ファイルが残った")

    def test_a_briefly_busy_file_is_replaced_after_a_retry(self):
        # Windows では、ウイルス対策などが一瞬ファイルを開いていると、置き換えが PermissionError になる
        real_replace = os.replace
        calls = []

        def busy_twice(source, target):
            calls.append(target)
            if len(calls) <= 2:
                raise PermissionError(32, "used by another process")
            real_replace(source, target)

        with mock.patch.object(cv2_utils.os, "replace", busy_twice), mock.patch.object(cv2_utils.time, "sleep"):
            self.assertTrue(cv2_utils.save_image(str(self.path), self.picture))
        self.assertEqual(len(calls), 3)
        self.assertTrue(np.array_equal(cv2_utils.load_image(str(self.path)), self.picture))
        self.assertEqual(self.leftovers(), [])


class PartsMixerSaveRightAfterDrawingTest(unittest.TestCase):

    def test_saving_all_right_after_drawing_saves_the_new_mask(self):
        import parts_mixer

        window, _ = processed_window(self, parts_mixer, "PartsMixerWindow")
        window.check_auto_trim.setChecked(False)
        window._preview_timer.stop()
        window._do_update_previews()  # マスクの無い 4 パターン（保存のボタンが押せる状態）
        stroke(window.mouth_canvas, MOUTH_AREA)
        self.assertTrue(window._preview_timer.isActive(), "作り直しを待っていない（テストの前提が崩れた）")
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(parts_mixer.QFileDialog, "getExistingDirectory", return_value=folder), \
                    mock.patch.object(parts_mixer.QMessageBox, "information"), \
                    mock.patch.object(parts_mixer.QMessageBox, "warning") as warning:
                window._save_all()  # 手を止めて 200ms たつ前に保存する
            warning.assert_not_called()
            saved = cv2_utils.load_image(os.path.join(folder, "tomari_sample_eyeOFF_mouthON.png"))
        self.assertIsNotNone(saved)
        base = window.items[window.base_index].aligned_image
        self.assertGreater(changed(saved, base, MOUTH_AREA), 300, "保存した絵に、描いた口のマスクが入っていない")
        self.assertTrue(np.array_equal(saved, window.generated_patterns[2]))  # eyeOFF_mouthON


if __name__ == "__main__":
    unittest.main()
