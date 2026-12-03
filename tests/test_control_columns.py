"""操作の列（ボタンや数値欄を縦に並べた物）を見張るテスト。

    uv run python -m unittest discover -s tests -v

- 窓を最小の大きさにすると、Qt は列の中のボタンや数値欄を、文字が読めないほど低く押しつぶしていた。
  Mask Composer（最小 1400x900。1080p の画面では、この大きさで開く）では「分割＆位置合わせ」の文字が
  見えず、SimpleAligner（最小 1000x700）・GridTiler（最小 400x300）も同じだった。
  今は列を縦にスクロールできる枠（qt_layout.scrollable_column）に入れ、どれも元の高さのままにする。
- 列をスクロールできる時は、数値欄・選択欄・スライダーの上でも、ホイールで列を動かす
  （値を変えるのは、クリックして選んだ欄だけ。列が全部見えている時は、前と同じ）。

画面は出しません。設定（QSettings）は、一時フォルダの INI ファイルに差し替えます。
"""
import importlib
import os
import sys
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_saving import open_window  # noqa: E402

# ツール・窓のクラス・列のいちばん上と下にある物（下の物は、窓が低いとスクロールしないと見えない）
TOOLS = (
    ("mask_composer", "MaskComposerWindow", "combo_grid", "btn_save"),
    ("parts_mixer", "PartsMixerWindow", "combo_grid", "btn_save"),
    ("simple_aligner_app", "SimpleAlignerWindow", "btn_roi_select", "btn_save_all"),
    ("grid_tiler", "GridTilerWindow", "combo_grid", "btn_save"),
)


def setUpModule():
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])


def pump(seconds=0.05):
    from PySide6.QtWidgets import QApplication

    end = time.time() + seconds
    while True:
        QApplication.processEvents()
        if time.time() >= end:
            break
        time.sleep(0.005)


def column_root(window, widget):
    """widget が入っている列（splitter に入れてある物。GridTiler は窓の中身そのもの）"""
    from PySide6.QtWidgets import QSplitter

    central = window.centralWidget()
    while widget is not central and not isinstance(widget.parentWidget(), QSplitter):
        widget = widget.parentWidget()
    return widget


def squeezed(root):
    """root の中で、要る高さより低くされたボタン・数値欄・選択欄など"""
    from PySide6.QtWidgets import (
        QAbstractButton, QAbstractSlider, QAbstractSpinBox, QComboBox, QScrollBar, QWidget,
    )

    found = []
    for widget in root.findChildren(QWidget):
        if not isinstance(widget, (QAbstractButton, QAbstractSpinBox, QComboBox, QAbstractSlider)):
            continue
        if isinstance(widget, QScrollBar) or not widget.isVisible():
            continue
        if widget.height() < widget.minimumSizeHint().height():
            name = widget.text() if isinstance(widget, QAbstractButton) else type(widget).__name__
            found.append(f"{name}={widget.height()}/{widget.minimumSizeHint().height()}")
    return found


def wheel(widget, steps):
    """widget の真ん中で、ホイールを steps 段回す（正は上・奥へ）"""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    position = QPointF(widget.width() / 2, widget.height() / 2)
    event = QWheelEvent(
        position, widget.mapToGlobal(position), QPoint(0, 0), QPoint(0, 120 * steps),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
    )
    QApplication.sendEvent(widget, event)


class ControlColumnTest(unittest.TestCase):
    def open(self, module_name, window_class):
        module = importlib.import_module(module_name)
        if module_name == "grid_tiler":  # GridTiler は設定を使わない
            window = getattr(module, window_class)()
            self.addCleanup(window.close)
        else:
            window = open_window(self, module, window_class)
        window.show()
        pump()
        return window

    def make_short(self, window, height):
        """最小の大きさより低くする（列が窓に収まらない時を作る）"""
        window.setMinimumSize(1, 1)  # 0 だと「決めていない」になり、Qt が列の要る高さを最小にしてしまう（本物は決めてある）
        window.resize(window.width(), height)
        pump()

    def scroll_area_of(self, widget):
        from qt_layout import ColumnScrollArea

        while widget is not None and not isinstance(widget, ColumnScrollArea):
            widget = widget.parentWidget()
        self.assertIsNotNone(widget, "列が、スクロールできる枠に入っていない")
        return widget

    def test_controls_keep_their_height_in_a_short_window(self):
        # 前は、ここでボタンなどが押しつぶされていた（例えば「分割＆位置合わせ」が 36px → 18px で、文字が見えない）
        for module_name, window_class, top, bottom in TOOLS:
            with self.subTest(window_class):
                window = self.open(module_name, window_class)
                self.make_short(window, 400 if module_name != "grid_tiler" else 200)
                column = column_root(window, getattr(window, top))
                self.assertEqual(squeezed(column), [], "窓が低い時に、列の中の物が押しつぶされた")

    def test_the_bottom_of_a_column_can_be_scrolled_into_view(self):
        for module_name, window_class, top, bottom in TOOLS:
            with self.subTest(window_class):
                window = self.open(module_name, window_class)
                self.make_short(window, 400 if module_name != "grid_tiler" else 200)
                button = getattr(window, bottom)
                scroll = self.scroll_area_of(button)
                self.assertTrue(scroll.verticalScrollBar().isVisible(), "列が収まらないのに、スクロールバーが出ない")
                self.assertTrue(button.visibleRegion().isEmpty(), "この高さなら、下のボタンは隠れているはず")
                scroll.ensureWidgetVisible(button)
                pump()
                self.assertFalse(button.visibleRegion().isEmpty(), "スクロールしても、下のボタンが見えない")
                self.assertEqual(button.height(), button.minimumSizeHint().height())

    def test_a_column_that_fits_shows_no_scroll_bar(self):
        for module_name, window_class, top, bottom in TOOLS:
            with self.subTest(window_class):
                window = self.open(module_name, window_class)
                window.resize(window.width(), 1600)
                pump()
                scroll = self.scroll_area_of(getattr(window, bottom))
                self.assertFalse(scroll.verticalScrollBar().isVisible())
                self.assertFalse(getattr(window, bottom).visibleRegion().isEmpty())

    def test_windows_ask_for_the_whole_column(self):
        # 窓を開く時の大きさは、列が全部見える高さから決まる（枠に入れる前と同じ。画面に収まる範囲で）。
        # QScrollArea のままだと、フォントの 24 行分までしか求めず、窓が低く開いて、列をスクロールさせていた
        for module_name, window_class, top, bottom in TOOLS:
            with self.subTest(window_class):
                window = self.open(module_name, window_class)
                scroll = self.scroll_area_of(getattr(window, bottom))
                self.assertGreaterEqual(scroll.sizeHint().height(), scroll.widget().sizeHint().height())

    def test_a_narrow_column_is_not_cut_by_the_scroll_bar(self):
        # 列の幅の下限（Mask Composer は 250px）は、縦のスクロールバーが出ても守る（中身が右で欠けない）
        for module_name, window_class in (("mask_composer", "MaskComposerWindow"), ("parts_mixer", "PartsMixerWindow")):
            with self.subTest(window_class):
                window = self.open(module_name, window_class)
                self.make_short(window, 400)
                window.main_splitter.setSizes([0, 2000, 400])  # 左の列を、いちばん狭くする
                pump()
                scroll = self.scroll_area_of(window.btn_save)
                self.assertTrue(scroll.verticalScrollBar().isVisible())
                self.assertGreaterEqual(scroll.widget().width(), 250)
                self.assertGreaterEqual(scroll.viewport().width(), 250)

    def test_drops_still_go_to_the_window(self):
        # ドロップは窓が受け取る（setAcceptDrops は窓にある）。落とされた物を渡す相手は、Qt と同じく、
        # 受け取る設定の物まで親をたどって探す。枠がドロップを受け取る設定になると、窓に届かなくなる
        for module_name, window_class, top, bottom in TOOLS:
            if module_name == "simple_aligner_app":  # 列にドロップの場所が無い
                continue
            with self.subTest(window_class):
                window = self.open(module_name, window_class)
                target = window.drop_zone
                while target is not None and not target.isWindow() and not target.acceptDrops():
                    target = target.parentWidget()
                self.assertIs(target, window)


class WheelOverColumnTest(unittest.TestCase):
    """列をスクロールできる時の、ホイールの扱い（Mask Composer の左の列で確かめる）"""

    def setUp(self):
        import mask_composer

        self.window = open_window(self, mask_composer, "MaskComposerWindow")
        self.window.show()
        self.window.activateWindow()
        pump()
        self.spin = self.window.spin_brush_size
        self.scroll = ControlColumnTest.scroll_area_of(self, self.spin)
        self.bar = self.scroll.verticalScrollBar()

    def make_short(self):
        self.window.setMinimumSize(1, 1)  # 0 だと「決めていない」になり、Qt が列の要る高さを最小にしてしまう
        self.window.resize(self.window.width(), 400)
        pump()
        self.assertTrue(self.bar.isVisible())

    def choose(self, field, reason=None):
        """使う人が欄を選んだ時と同じフォーカスを付ける（初めはクリック）"""
        from PySide6.QtCore import Qt

        field.setFocus(reason or Qt.FocusReason.MouseFocusReason)
        pump()
        self.assertTrue(field.hasFocus())

    def assert_wheel_scrolls_the_column(self, field):
        self.bar.setValue(0)
        wheel(field, -1)  # 手前に回す（列は下へ動く）
        self.assertGreater(self.bar.value(), 0, f"{type(field).__name__} の上で、列が動かない")

    def assert_wheel_changes_the_value(self, field):
        self.bar.setValue(0)
        before = field.value()
        wheel(field, 1)
        self.assertEqual(field.value(), before + field.singleStep())
        self.assertEqual(self.bar.value(), 0)

    def test_the_wheel_scrolls_the_column_over_an_unchosen_field(self):
        # 前は、列をスクロールしようとしても、上にあった数値欄・選択欄・スライダーの値が変わっていた
        self.make_short()
        size, grid = self.spin.value(), self.window.combo_grid.currentIndex()
        threshold, feather = self.window.spin_issue_threshold.value(), self.window.slider_feather.value()
        for field in (self.spin, self.window.combo_grid, self.window.spin_issue_threshold, self.window.slider_feather):
            self.assert_wheel_scrolls_the_column(field)
        self.assertEqual(self.spin.value(), size)
        self.assertEqual(self.window.combo_grid.currentIndex(), grid)
        self.assertEqual(self.window.spin_issue_threshold.value(), threshold)
        self.assertEqual(self.window.slider_feather.value(), feather)

    def test_the_field_focused_when_the_window_opened_does_not_take_the_wheel(self):
        # 窓を開くと、Qt は最初の欄（分割サイズ）にフォーカスを付ける。それを「選んだ」としない
        self.make_short()
        combo = self.window.combo_grid
        self.assertTrue(combo.hasFocus(), "窓を開いた時のフォーカスが、分割サイズの欄に無い（前提が変わった）")
        grid = combo.currentIndex()
        self.assert_wheel_scrolls_the_column(combo)
        self.assertEqual(combo.currentIndex(), grid)

    def test_a_chosen_field_still_takes_the_wheel(self):
        self.make_short()
        self.choose(self.spin)
        self.assert_wheel_changes_the_value(self.spin)

    def test_moving_to_another_field_releases_the_first(self):
        from PySide6.QtCore import Qt

        self.make_short()
        threshold = self.window.spin_issue_threshold
        self.choose(self.spin)
        self.choose(threshold, Qt.FocusReason.TabFocusReason)  # Tab で次の欄へ
        size = self.spin.value()
        self.assert_wheel_scrolls_the_column(self.spin)
        self.assertEqual(self.spin.value(), size)
        self.assert_wheel_changes_the_value(threshold)

    def test_switching_to_another_app_and_back_keeps_the_choice(self):
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QFocusEvent
        from PySide6.QtWidgets import QApplication

        self.make_short()
        self.choose(self.spin)
        for kind in (QEvent.Type.FocusOut, QEvent.Type.FocusIn):  # 窓が裏に回って、また前に出た
            QApplication.sendEvent(self.spin, QFocusEvent(kind, Qt.FocusReason.ActiveWindowFocusReason))
        self.assert_wheel_changes_the_value(self.spin)

    def test_when_the_column_fits_the_wheel_changes_the_value_as_before(self):
        self.window.resize(self.window.width(), 1600)
        pump()
        self.assertFalse(self.bar.isVisible())
        self.assert_wheel_changes_the_value(self.spin)

    def test_the_wheel_does_not_give_focus(self):
        # ホイールでフォーカスを取ると（Qt の WheelFocus）、回しただけで「選んだ欄」になってしまう
        from PySide6.QtCore import Qt

        for field in (self.spin, self.window.combo_grid, self.window.spin_issue_threshold):
            self.assertEqual(field.focusPolicy(), Qt.FocusPolicy.StrongFocus, type(field).__name__)


if __name__ == "__main__":
    unittest.main()
