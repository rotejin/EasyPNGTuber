"""
操作の列（ボタンや数値欄を縦に並べた物）を、縦にスクロールできる枠に入れる。

各ツールは、窓の最小の大きさを setMinimumSize で決めている。列が要る高さより窓を低くすると、
Qt は列の中のボタンや数値欄を、文字が読めないほど低く押しつぶしていた。例えば Mask Composer は、
1080p の画面では最小の 1400x900 で開き（Qt は、窓を画面の高さの 2/3 までの大きさで開く）、
「分割＆位置合わせ」のボタンの文字が見えなかった。
枠に入れると、どれも元の高さのまま、足りない分だけ縦にスクロールできる。
"""
from PySide6.QtCore import QEvent, QObject, QSize, Qt
from PySide6.QtWidgets import (
    QAbstractSlider, QAbstractSpinBox, QApplication, QComboBox, QFrame, QScrollArea, QStyle, QWidget,
)

# Qt の QWIDGETSIZE_MAX（幅や高さに上限を決めていない時の値。PySide6 からは読めない）
_NO_LIMIT = (1 << 24) - 1

# マウスが上にあるだけで、ホイールで値が変わる物
_WHEEL_WIDGETS = (QAbstractSpinBox, QComboBox, QAbstractSlider)


def _minimum_width(column: QWidget) -> int:
    """列の最小の幅（setMinimumWidth で決めてあれば、それ。Qt と同じ）"""
    return column.minimumWidth() or column.minimumSizeHint().width()


class ColumnScrollArea(QScrollArea):
    """操作の列を入れる、縦にだけスクロールする枠（scrollable_column で作る）"""

    def sizeHint(self) -> QSize:
        # QScrollArea は、フォントの 24 行分までの高さしか求めない。ここでは、列が全部見える高さを求める
        # （窓を開く時の大きさに使われる。画面に収まるなら、枠に入れる前と同じ大きさで開く）
        column = self.widget()
        if column is None:
            return super().sizeHint()
        hint = column.sizeHint()
        height = hint.height()
        if column.hasHeightForWidth():
            # 折り返す文字があると、列が狭いほど高さが要る。いちばん狭い時でも全部見える高さにする
            height = max(height, column.heightForWidth(_minimum_width(column)))
        frame = 2 * self.frameWidth()
        return QSize(hint.width() + frame, height + frame)


# 使う人が欄を選んだ時のフォーカスの理由（クリック・Tab・ショートカット）
_CHOSEN_BY_USER = (
    Qt.FocusReason.MouseFocusReason, Qt.FocusReason.TabFocusReason,
    Qt.FocusReason.BacktabFocusReason, Qt.FocusReason.ShortcutFocusReason,
)
# 選んだままにしておく理由（ほかのアプリに移って戻った・選択欄の一覧を開いて閉じた）
_KEEPS_CHOICE = (Qt.FocusReason.ActiveWindowFocusReason, Qt.FocusReason.PopupFocusReason)
_CHOSEN = "easyPngTuberChosen"  # 選んだ欄に付ける印（Qt のプロパティ）


class _WheelScrollsColumn(QObject):
    """列をスクロールできる時は、数値欄・選択欄・スライダーの上でも、ホイールで列を動かす。

    これらは、マウスが上にあるだけでホイールを受け取り、値を変えてしまう。列をスクロールしようとして、
    気づかずに分割サイズやしきい値を変えないようにする。クリックや Tab で選んだ欄は、今まで通りホイールで
    値を変える。窓を開いた時に Qt が最初の欄に付けるフォーカスは、選んだことにしない（Mask Composer では
    分割サイズの欄に付くので、フォーカスがあるかどうかだけで決めると、ホイールで分割サイズが変わる）。
    列が全部見えている時は、何もしない（今まで通り、上でホイールを回せば値が変わる）。
    """

    def __init__(self, scroll: QScrollArea):
        super().__init__(scroll)
        self.scroll = scroll

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        kind = event.type()
        if kind == QEvent.Type.FocusIn:
            if event.reason() in _CHOSEN_BY_USER:
                watched.setProperty(_CHOSEN, True)
        elif kind == QEvent.Type.FocusOut:
            if event.reason() not in _KEEPS_CHOICE:
                watched.setProperty(_CHOSEN, False)
        elif (kind == QEvent.Type.Wheel and not watched.property(_CHOSEN)
                and self.scroll.verticalScrollBar().isVisible()):
            QApplication.sendEvent(self.scroll.verticalScrollBar(), event)
            return True
        return False


def scrollable_column(column: QWidget) -> ColumnScrollArea:
    """column を、縦にスクロールできる枠に入れて返す（splitter などには、column の代わりに枠を入れる）。

    column の中身を全部作ってから呼ぶこと（ホイールの扱いを、その時にある欄に付けるため）。
    column の幅の制限（setMinimumWidth・setMaximumWidth）は、縦のスクロールバーの分だけ広げて、枠にも付ける
    （スクロールバーが出ても、列の中身が欠けないように）。
    """
    scroll = ColumnScrollArea()
    scroll.setWidget(column)
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Tab で枠そのものに止まらない（枠に入れる前と同じ順で移る）
    bar = scroll.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent, None, scroll)
    scroll.setMinimumWidth(_minimum_width(column) + bar)
    if column.maximumWidth() < _NO_LIMIT:
        scroll.setMaximumWidth(column.maximumWidth() + bar)

    guard = _WheelScrollsColumn(scroll)
    for widget in column.findChildren(QWidget):
        if isinstance(widget, _WHEEL_WIDGETS):
            # ホイールでフォーカスを取らない（ホイールを回しただけで「選んだ欄」になってしまう）
            if widget.focusPolicy() == Qt.FocusPolicy.WheelFocus:
                widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            widget.installEventFilter(guard)
    return scroll
