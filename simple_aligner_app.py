"""
Simple Aligner - 位置合わせ専用モジュール
ブラシやパーツ機能を省いたシンプル版
"""
import os
import sys
import warnings
import cv2
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QMessageBox, QListWidget,
    QListWidgetItem, QGroupBox, QSplitter, QScrollArea, QProgressDialog,
    QCheckBox, QSpinBox, QDoubleSpinBox
)
from PySide6.QtCore import Qt, Signal, QPoint, QMimeData, QSettings, QThread
from PySide6.QtGui import QPixmap, QMouseEvent, QDragEnterEvent, QDropEvent

from aligner import Aligner, AlignConfig
from qt_japanese import use_japanese_qt_texts
from qt_layout import scrollable_column
from cv2_utils import (
    load_image,
    save_image,
    convert_to_qimage,
    composite_on_checkerboard,
    compute_common_valid_rect,
    crop_image
)


class ImageItem:
    """画像アイテム"""
    def __init__(self, path: str):
        self.path = path
        self.name = Path(path).name
        self.image: Optional[np.ndarray] = None
        self.clear_alignment()

    def clear_alignment(self):
        """位置合わせの結果を消して、「未実行」に戻す（元の画像 image は残す）"""
        self.aligned_image: Optional[np.ndarray] = None
        self.aligned_valid_mask: Optional[np.ndarray] = None  # 255=有効領域
        self.alignment_success: bool = False
        self.alignment_score: float = 0.0
        self.alignment_method: str = ""
        self.alignment_inliers: int = 0
        self.alignment_total_matches: int = 0
        self.alignment_error: str = ""

    def set_alignment(self, outcome: "AlignOutcome"):
        """位置合わせの結果を入れる（窓のスレッドで呼ぶ）"""
        self.aligned_image = outcome.aligned_image
        self.aligned_valid_mask = outcome.valid_mask
        self.alignment_success = outcome.success
        self.alignment_score = outcome.score
        self.alignment_method = outcome.method
        self.alignment_inliers = outcome.inliers
        self.alignment_total_matches = outcome.total_matches
        self.alignment_error = outcome.error


@dataclass
class AlignOutcome:
    """1 枚の位置合わせの結果（ImageItem に入れる値）"""
    aligned_image: np.ndarray
    valid_mask: np.ndarray  # 255=有効領域
    success: bool
    score: float
    method: str = ""
    inliers: int = 0
    total_matches: int = 0
    error: str = ""

    @classmethod
    def failed(cls, image: np.ndarray, error: str) -> "AlignOutcome":
        """位置合わせできなかった時の結果（変換の行列が出なかった時と同じく、元の画像のまま）"""
        return cls(image.copy(), np.full(image.shape[:2], 255, dtype=np.uint8), False, 0.0, error=error)


def align_to_base(aligner: Aligner, base_image: np.ndarray, image: np.ndarray,
                  roi_mask: Optional[np.ndarray]) -> AlignOutcome:
    """image を base_image に位置合わせする。窓の物には触らないので、別のスレッドから呼べる。"""
    result = aligner.align(base_image, image, base_mask=roi_mask)
    if result['matrix'] is not None:
        h, w = base_image.shape[:2]
        aligned, valid_mask = aligner.apply_transform_with_mask(image, result['matrix'], (w, h))
    else:
        # 変換の行列が出なかった時は、元の画像のまま
        aligned, valid_mask = image.copy(), np.full(image.shape[:2], 255, dtype=np.uint8)
    return AlignOutcome(
        aligned_image=aligned,
        valid_mask=valid_mask,
        success=bool(result['success']),
        score=result['score'],
        method=result.get('method', ''),
        inliers=int(result.get('inliers', 0)),
        total_matches=int(result.get('total_matches', 0)),
        error=result.get('error_message', ''),
    )


class AlignWorker(QThread):
    """位置合わせを、窓とは別のスレッドで 1 枚ずつ行う。

    前は窓のスレッドで位置合わせしていたので、その間は窓が固まり、進み具合も 1 枚ごとにしか
    変わらなかった。窓の物（ImageItem・ウィジェット）には触らず、始める時に受け取った画像だけを
    使う。1 枚ごとの結果を item_done で窓に返し（窓の側で ImageItem に入れる）、最後に all_done で
    知らせる。止める合図は 1 枚ごとに見るので、いま位置合わせしている 1 枚が終わったところで止まる。
    知らせの名前は、QThread がもともと持つ finished（スレッドが終わった合図）とは別にする。
    """
    item_started = Signal(int, int, str)  # (何枚目か（0 から）, 全部の枚数, 画像の名前)
    item_done = Signal(object, object)    # (ImageItem, AlignOutcome)
    all_done = Signal(int, int)           # (位置合わせした枚数, 全部の枚数)

    def __init__(self, base_image: np.ndarray, roi_mask: Optional[np.ndarray],
                 items: List[ImageItem], parent=None):
        super().__init__(parent)
        self.base_image = base_image
        self.roi_mask = roi_mask
        # 画像と名前は、ここ（窓のスレッド）で受け取っておく。別のスレッドから ImageItem を読まない
        self.jobs = [(item, item.image, item.name) for item in items]
        self.aligner = Aligner(AlignConfig())

    def run(self):
        done = 0
        try:
            for position, (item, image, name) in enumerate(self.jobs):
                if self.isInterruptionRequested():
                    break
                self.item_started.emit(position, len(self.jobs), name)
                try:
                    outcome = align_to_base(self.aligner, self.base_image, image, self.roi_mask)
                except Exception as e:  # 1 枚の失敗で、残りを止めない
                    outcome = AlignOutcome.failed(image, f"エラー: {e}")
                self.item_done.emit(item, outcome)
                done += 1
        finally:
            # 何があっても、終わったことは知らせる（知らせないと、窓が「処理中」のままになる）
            self.all_done.emit(done, len(self.jobs))

    def stop_and_wait(self):
        """止める合図を出し、窓への知らせを外して、スレッドが終わるまで待つ（窓を閉じる時用）。

        時間は区切らない。区切ると、時間切れの時に、動いているスレッドが壊されて落ちる
        （QThread: Destroyed while thread is still running）。待つのは、いま位置合わせ
        している 1 枚が終わるまで。
        """
        if not self.isRunning():
            return
        self.requestInterruption()
        with warnings.catch_warnings():
            # つながっていないシグナルを外すと、PySide6 が RuntimeWarning を出す（害はない）
            warnings.simplefilter("ignore", RuntimeWarning)
            for signal in (self.item_started, self.item_done, self.all_done):
                signal.disconnect()
        self.wait()


@dataclass
class AlignJob:
    """窓の側で覚えておく、いま動いている位置合わせの様子"""
    kind: str  # "current"（選んでいる 1 枚）・"all"（一括）・"retry"（低スコアのみ再試行）
    items: List[ImageItem]
    done: int = 0
    succeeded: int = 0

    @property
    def total(self) -> int:
        return len(self.items)


class SimplePreviewWidget(QWidget):
    """シンプルなプレビューウィジェット"""

    roi_selected = Signal(int, int, int, int)

    # 倍率の範囲。「ウィンドウに合わせる」と縮小・拡大のボタンで、同じ範囲を使う
    # （前は合わせる方だけ 1% まで下がり、10% 未満に合わせたあとで縮小を押すと、10% に大きくなった）
    MIN_SCALE = 0.01
    MAX_SCALE = 5.0

    def __init__(self, parent=None):
        super().__init__(parent)

        self.base_image: Optional[np.ndarray] = None
        self._base_shown: Optional[np.ndarray] = None  # ベース画像を表示用に重ねた物
        self.overlay_image: Optional[np.ndarray] = None
        self.scale = 1.0

        # ROI
        self.roi_mode = False
        self.roi_start = None
        self.roi_current = None
        self.roi_rect = None
        self.dragging = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.label = QLabel("画像を選択してください")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setStyleSheet("background-color: #2b2b2b; color: #888;")

        self.scroll = QScrollArea()
        self.scroll.setWidget(self.label)
        self.scroll.setWidgetResizable(True)
        layout.addWidget(self.scroll)

    def set_base_image(self, image: Optional[np.ndarray]):
        self.base_image = image
        self._base_shown = None  # 次に見せる時に、重ね直す
        self._update_display()

    def set_overlay_image(self, image: Optional[np.ndarray]):
        self.overlay_image = image
        self._update_display()

    def set_roi_mode(self, enabled: bool):
        self.roi_mode = enabled
        self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)

    def set_roi(self, x: int, y: int, w: int, h: int):
        self.roi_rect = (x, y, w, h)
        self._update_display()

    def clear_roi(self):
        self.roi_rect = None
        self.roi_start = None
        self.roi_current = None
        self._update_display()

    def fit_to_window(self):
        if self.base_image is None:
            return

        viewport = self.scroll.viewport()
        img_h, img_w = self.base_image.shape[:2]

        scale_w = (viewport.width() - 20) / img_w
        scale_h = (viewport.height() - 20) / img_h
        self.scale = max(self.MIN_SCALE, min(scale_w, scale_h, 1.0))
        self._update_display()

    def _update_display(self):
        if self.base_image is None:
            self.label.setText("画像を選択してください")
            return

        # 表示画像を作成（BGRA のベースは、チェッカーボードの上に重ねて、透明な所が分かるようにする。
        # 前はアルファを捨てていたので、透明な所が、そこに残っている色（ふつうは黒）で見えていた）。
        # 重ねるのは、ベース画像を受け取ったあと最初に見せる時だけ（範囲のドラッグ中などは重ね直さない）。
        # 取っておく物は書き換えられないようにしてある（下の _draw_roi は、コピーしてから描く）
        if self._base_shown is None:
            self._base_shown = composite_on_checkerboard(self.base_image)
            self._base_shown.setflags(write=False)
        display = self._base_shown

        # オーバーレイ
        if self.overlay_image is not None:
            overlay = self.overlay_image
            if overlay.shape[:2] != display.shape[:2]:
                overlay = cv2.resize(overlay, (display.shape[1], display.shape[0]))
            if len(overlay.shape) == 3 and overlay.shape[2] == 4:
                # 差分を、そのアルファの半分の重みでベースに重ねる。OpenCV の blendLinear で計算する
                # （前は numpy の float の大きな配列を何枚も作っていて、1209x2166 の画像で 1 回 0.2 秒ほど
                # 窓が止まった。位置合わせが終わった時と、一覧で画像を選ぶたびに描き直す）。
                # 値は正確な値の四捨五入になる（前は切り捨てで、1 段まで暗かった）
                weight = overlay[:, :, 3].astype(np.float32) * np.float32(0.5 / 255.0)
                display = cv2.blendLinear(display, cv2.cvtColor(overlay, cv2.COLOR_BGRA2BGR), 1.0 - weight, weight)
            else:
                display = cv2.addWeighted(display, 0.5, overlay, 0.5, 0)

        # ROI描画
        display = self._draw_roi(display)

        # スケール（細い画像でも 1px 以上にする。0 になると cv2.resize が例外を出し、表示が止まった）
        if self.scale != 1.0:
            h, w = display.shape[:2]
            display = cv2.resize(display, (max(1, int(w * self.scale)), max(1, int(h * self.scale))))

        # 表示
        qimage = convert_to_qimage(display)
        self.label.setPixmap(QPixmap.fromImage(qimage))

    def _draw_roi(self, image: np.ndarray) -> np.ndarray:
        result = image.copy()
        color = (0, 162, 232)  # 水色

        # ドラッグ中
        if self.roi_mode and self.roi_start and self.roi_current:
            x1, y1 = self.roi_start
            x2, y2 = self.roi_current
            x, y = min(x1, x2), min(y1, y2)
            w, h = abs(x2 - x1), abs(y2 - y1)
            if w > 0 and h > 0:
                overlay = result.copy()
                cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
                result = cv2.addWeighted(overlay, 0.3, result, 0.7, 0)
                cv2.rectangle(result, (x, y), (x + w, y + h), color, 2)

        # 確定済み
        elif self.roi_rect:
            x, y, w, h = self.roi_rect
            overlay = result.copy()
            cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
            result = cv2.addWeighted(overlay, 0.2, result, 0.8, 0)
            cv2.rectangle(result, (x, y), (x + w, y + h), color, 2)

        return result

    def _screen_to_image(self, x: int, y: int) -> tuple:
        pixmap = self.label.pixmap()
        if pixmap and not pixmap.isNull():
            offset_x = (self.label.width() - pixmap.width()) // 2
            offset_y = (self.label.height() - pixmap.height()) // 2
            x = x - max(0, offset_x)
            y = y - max(0, offset_y)
        return int(x / self.scale), int(y / self.scale)

    def mousePressEvent(self, event: QMouseEvent):
        if self.base_image is None or not self.roi_mode:
            return

        pos = self.label.mapFrom(self, event.position().toPoint())
        img_x, img_y = self._screen_to_image(pos.x(), pos.y())

        self.dragging = True
        self.roi_start = (img_x, img_y)
        self.roi_current = (img_x, img_y)

    def mouseMoveEvent(self, event: QMouseEvent):
        if not self.dragging or not self.roi_mode:
            return

        pos = self.label.mapFrom(self, event.position().toPoint())
        img_x, img_y = self._screen_to_image(pos.x(), pos.y())
        self.roi_current = (img_x, img_y)
        self._update_display()

    def mouseReleaseEvent(self, event: QMouseEvent):
        if not self.dragging or not self.roi_mode:
            return

        pos = self.label.mapFrom(self, event.position().toPoint())
        img_x, img_y = self._screen_to_image(pos.x(), pos.y())

        self.dragging = False

        if self.roi_start:
            x1, y1 = self.roi_start
            x = min(x1, img_x)
            y = min(y1, img_y)
            w = abs(img_x - x1)
            h = abs(img_y - y1)

            self.roi_start = None
            self.roi_current = None

            if w > 10 and h > 10:
                self.roi_selected.emit(x, y, w, h)


class SimpleAlignerWindow(QMainWindow):
    """シンプル位置合わせウィンドウ"""

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Simple Aligner - 位置合わせ専用")
        self.setMinimumSize(1000, 700)
        self.setAcceptDrops(True)

        # データ
        self.base_image: Optional[np.ndarray] = None
        self.base_path: str = ""
        self.images: List[ImageItem] = []
        self.current_index: int = -1
        self.roi: Optional[tuple] = None

        # 位置合わせは別のスレッド（AlignWorker）で行う。動いている間は align_job に様子を覚える
        self.worker: Optional[AlignWorker] = None
        self.progress: Optional[QProgressDialog] = None
        self.align_job: Optional[AlignJob] = None

        # 設定保存
        self.settings = QSettings("EasyPNGTuber", "SimpleAligner")
        self._last_base_dir = ""
        self._last_add_dir = ""
        self._last_save_dir = ""

        self._setup_ui()
        self._load_settings()
        self._update_trim_info_label()
        self._update_status_summary()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        layout = QHBoxLayout(central)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter = splitter

        # === 左パネル（画像リスト）===
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        # ベース画像
        base_group = QGroupBox("ベース画像")
        base_layout = QVBoxLayout(base_group)

        self.btn_load_base = QPushButton("ベース画像を選択...")
        self.btn_load_base.clicked.connect(self._load_base_image)
        base_layout.addWidget(self.btn_load_base)

        self.lbl_base = QLabel("未選択")
        self.lbl_base.setStyleSheet("color: #888;")
        base_layout.addWidget(self.lbl_base)

        left_layout.addWidget(base_group)

        # 差分画像リスト
        diff_group = QGroupBox("差分画像")
        diff_layout = QVBoxLayout(diff_group)

        self.btn_add_images = QPushButton("画像を追加...")
        self.btn_add_images.clicked.connect(self._add_images)
        diff_layout.addWidget(self.btn_add_images)

        self.image_list = QListWidget()
        self.image_list.currentRowChanged.connect(self._on_image_selected)
        diff_layout.addWidget(self.image_list)

        self.btn_clear_images = QPushButton("リストをクリア")
        self.btn_clear_images.clicked.connect(self._clear_images)
        diff_layout.addWidget(self.btn_clear_images)

        left_layout.addWidget(diff_group)

        splitter.addWidget(left_panel)

        # === 中央（プレビュー）===
        self.preview = SimplePreviewWidget()
        self.preview.roi_selected.connect(self._on_roi_selected)
        splitter.addWidget(self.preview)

        # === 右パネル（操作）===
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        # ROI設定
        roi_group = QGroupBox("位置合わせ領域")
        roi_layout = QVBoxLayout(roi_group)

        self.btn_roi_select = QPushButton("領域を選択...")
        self.btn_roi_select.clicked.connect(self._start_roi_select)
        roi_layout.addWidget(self.btn_roi_select)

        self.lbl_roi = QLabel("未設定（全体）")
        self.lbl_roi.setStyleSheet("color: #888;")
        roi_layout.addWidget(self.lbl_roi)

        self.btn_roi_clear = QPushButton("クリア")
        self.btn_roi_clear.clicked.connect(self._on_clear_roi_clicked)
        self.btn_roi_clear.setEnabled(False)
        roi_layout.addWidget(self.btn_roi_clear)

        right_layout.addWidget(roi_group)

        # 位置合わせ
        align_group = QGroupBox("位置合わせ")
        align_layout = QVBoxLayout(align_group)

        self.btn_align_current = QPushButton("選択画像を位置合わせ")
        self.btn_align_current.clicked.connect(self._align_current)
        align_layout.addWidget(self.btn_align_current)

        self.btn_align_all = QPushButton("全画像を一括位置合わせ")
        self.btn_align_all.setStyleSheet("background-color: #2563eb; color: white;")
        self.btn_align_all.clicked.connect(self._align_all)
        align_layout.addWidget(self.btn_align_all)

        retry_threshold_layout = QHBoxLayout()
        retry_threshold_layout.addWidget(QLabel("再試行しきい値:"))
        self.spin_retry_threshold = QDoubleSpinBox()
        self.spin_retry_threshold.setRange(0.0, 1.0)
        self.spin_retry_threshold.setSingleStep(0.05)
        self.spin_retry_threshold.setDecimals(2)
        self.spin_retry_threshold.setValue(max(0.6, AlignConfig().success_score_threshold))
        self.spin_retry_threshold.valueChanged.connect(self._on_retry_threshold_changed)
        retry_threshold_layout.addWidget(self.spin_retry_threshold)
        align_layout.addLayout(retry_threshold_layout)

        self.btn_align_low_score = QPushButton("低スコアのみ再試行")
        self.btn_align_low_score.clicked.connect(self._align_low_score_only)
        align_layout.addWidget(self.btn_align_low_score)

        self.btn_next_issue = QPushButton("次の要調整画像へ")
        self.btn_next_issue.clicked.connect(self._jump_to_next_issue)
        align_layout.addWidget(self.btn_next_issue)

        self.btn_set_center_roi = QPushButton("中央ROIを自動設定")
        self.btn_set_center_roi.clicked.connect(self._set_center_roi)
        align_layout.addWidget(self.btn_set_center_roi)

        self.lbl_align_status = QLabel("")
        self.lbl_align_status.setWordWrap(True)
        align_layout.addWidget(self.lbl_align_status)

        right_layout.addWidget(align_group)

        # ステータス
        status_group = QGroupBox("ステータス")
        status_layout = QVBoxLayout(status_group)
        self.lbl_status_summary = QLabel("未実行")
        self.lbl_status_summary.setStyleSheet("color: #888;")
        self.lbl_status_summary.setWordWrap(True)
        status_layout.addWidget(self.lbl_status_summary)
        self.lbl_status_detail = QLabel("詳細: 画像を選択してください")
        self.lbl_status_detail.setStyleSheet("color: #888;")
        self.lbl_status_detail.setWordWrap(True)
        status_layout.addWidget(self.lbl_status_detail)
        right_layout.addWidget(status_group)

        # 表示
        view_group = QGroupBox("表示")
        view_layout = QVBoxLayout(view_group)

        self.lbl_zoom = QLabel("100%")
        self.lbl_zoom.setAlignment(Qt.AlignmentFlag.AlignCenter)
        view_layout.addWidget(self.lbl_zoom)

        zoom_btn_layout = QHBoxLayout()
        self.btn_zoom_out = QPushButton("-")
        self.btn_zoom_out.setFixedWidth(40)
        self.btn_zoom_out.clicked.connect(self._zoom_out)
        zoom_btn_layout.addWidget(self.btn_zoom_out)

        self.btn_zoom_in = QPushButton("+")
        self.btn_zoom_in.setFixedWidth(40)
        self.btn_zoom_in.clicked.connect(self._zoom_in)
        zoom_btn_layout.addWidget(self.btn_zoom_in)
        view_layout.addLayout(zoom_btn_layout)

        self.btn_zoom_fit = QPushButton("ウィンドウに合わせる")
        self.btn_zoom_fit.clicked.connect(self._zoom_fit)
        view_layout.addWidget(self.btn_zoom_fit)

        right_layout.addWidget(view_group)

        # 保存
        save_group = QGroupBox("保存")
        save_layout = QVBoxLayout(save_group)

        self.check_auto_trim = QCheckBox("位置合わせ余白を自動トリミング")
        self.check_auto_trim.setChecked(True)
        self.check_auto_trim.toggled.connect(self._update_trim_info_label)
        save_layout.addWidget(self.check_auto_trim)

        trim_margin_layout = QHBoxLayout()
        trim_margin_layout.addWidget(QLabel("マージン:"))
        self.spin_trim_margin = QSpinBox()
        self.spin_trim_margin.setRange(0, 100)
        self.spin_trim_margin.setValue(0)
        self.spin_trim_margin.setSuffix("px")
        self.spin_trim_margin.valueChanged.connect(self._update_trim_info_label)
        trim_margin_layout.addWidget(self.spin_trim_margin)
        trim_margin_layout.addStretch()
        save_layout.addLayout(trim_margin_layout)

        self.lbl_trim_info = QLabel("トリミング範囲: 未計算")
        self.lbl_trim_info.setStyleSheet("color: #888;")
        save_layout.addWidget(self.lbl_trim_info)

        self.btn_save_current = QPushButton("選択画像を保存...")
        self.btn_save_current.clicked.connect(self._save_current)
        save_layout.addWidget(self.btn_save_current)

        self.btn_save_all = QPushButton("全画像を一括保存...")
        self.btn_save_all.setStyleSheet("background-color: #16a34a; color: white;")
        self.btn_save_all.clicked.connect(self._save_all)
        save_layout.addWidget(self.btn_save_all)

        right_layout.addWidget(save_group)

        right_layout.addStretch()

        # 窓が低い時は、ボタンなどを押しつぶさずに、列をスクロールさせる（qt_layout を参照）
        splitter.addWidget(scrollable_column(right_panel))

        splitter.setSizes([200, 600, 200])
        layout.addWidget(splitter)

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        if self._refuse_while_aligning():
            return
        urls = event.mimeData().urls()
        if not urls:
            return

        paths = [url.toLocalFile() for url in urls
                 if url.toLocalFile().lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))]

        if not paths:
            return

        unreadable: List[str] = []

        # ベース画像が未設定なら最初の画像をベースに
        if self.base_image is None:
            first_path = paths[0]
            image = self._read_image(first_path)
            if image is not None:
                self._set_base(image, first_path)
            else:
                unreadable.append(first_path)
            paths = paths[1:]  # 残りを差分として追加

        # 残りを差分画像として追加
        unreadable += self._add_image_items(paths)

        if paths:
            self._last_add_dir = str(Path(paths[0]).parent)

        self._update_trim_info_label()
        self._update_status_summary()
        self._warn_unreadable(unreadable)

    def _read_image(self, path: str) -> Optional[np.ndarray]:
        """画像を読む。読めなければ None。

        グレーの画像はカラー（BGR）に直す。グレーのベースにアルファ付きの差分を重ねると、
        プレビューが例外で止まっていた（正方形の画像では、先に巨大な配列を作ろうとしていた）。
        16bit の画像は、load_image が 8bit に直す。
        """
        image = load_image(path)
        if image is not None and image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        return image

    def _add_image_items(self, paths: List[str]) -> List[str]:
        """差分画像を一覧に足す。読めなかった画像のパスを返す。"""
        unreadable = []
        for path in paths:
            item = ImageItem(path)
            item.image = self._read_image(path)
            if item.image is not None:
                self.images.append(item)
                list_item = QListWidgetItem(self._format_list_item_text(item))
                self.image_list.addItem(list_item)
            else:
                unreadable.append(path)
        return unreadable

    def _warn_unreadable(self, paths: List[str]):
        """読めなかった画像を、1 つの窓にまとめて知らせる（前は何も言わなかった）。"""
        if paths:
            QMessageBox.warning(
                self, "警告",
                "次の画像を読み込めませんでした（壊れているか、対応していない形式です）:\n"
                + "\n".join(Path(p).name for p in paths)
            )

    def _load_base_image(self):
        if self._refuse_while_aligning():
            return
        start_dir = self._last_base_dir or self._last_add_dir or ""
        path, _ = QFileDialog.getOpenFileName(
            self, "ベース画像を選択", start_dir, "Images (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if path:
            image = self._read_image(path)
            if image is None:
                # 読めなかった時は、前のベースのまま（前は、画面に古いベースを残したまま、
                # 中身だけ「ベースなし」になっていた）
                self._warn_unreadable([path])
                return
            self._set_base(image, path)

    def _set_base(self, image: np.ndarray, path: str):
        """ベース画像を差し替える。

        前のベースで位置合わせした結果は、新しいベースには合わないので消して「未実行」に戻す
        （一覧の差分画像は残す。前は残っていて、一括保存で新しいベースと混ざって出ていた）。
        位置合わせ領域（ROI）は、大きさが変わった時だけ消す（前は残っていて、新しいベースが
        小さいと領域が画像の外になり、位置合わせが全部失敗した）。
        """
        old_size = None if self.base_image is None else self.base_image.shape[:2]
        had_results = any(item.aligned_image is not None for item in self.images)
        # 今のベースと中身まで同じ画像を開き直しただけなら、座標の基準は変わらないので、
        # 結果も位置合わせ領域もそのまま使える（消さない）
        same_as_before = (self.base_image is not None and self.base_image.shape == image.shape
                          and np.array_equal(self.base_image, image))

        self.base_image = image
        self.base_path = path
        self._last_base_dir = str(Path(path).parent)
        self.lbl_base.setText(Path(path).name)
        self.lbl_base.setStyleSheet("color: #4ade80;")
        if same_as_before:
            return

        if self.roi is not None and old_size != image.shape[:2]:
            self._clear_roi()
        for index, item in enumerate(self.images):
            item.clear_alignment()
            self._update_list_item(index)
        self.lbl_align_status.setText("")

        self.preview.set_base_image(self.base_image)
        if 0 <= self.current_index < len(self.images):
            # 選んでいる差分は、位置合わせ前の画像で重ねて見せる
            self.preview.set_overlay_image(self.images[self.current_index].image)
            self._update_current_detail(self.images[self.current_index])
        else:
            self.preview.set_overlay_image(None)
        self.preview.fit_to_window()
        self._update_zoom_label()  # 前は、画面に合わせたあとも、前の倍率の表示のままだった
        self._update_trim_info_label()
        self._update_status_summary()
        if had_results:
            self.statusBar().showMessage("ベース画像を変えたので、位置合わせの結果を消しました。位置合わせをやり直してください")

    def _add_images(self):
        if self._refuse_while_aligning():
            return
        start_dir = self._last_add_dir or self._last_base_dir or ""
        paths, _ = QFileDialog.getOpenFileNames(
            self, "差分画像を追加", start_dir, "Images (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        unreadable = self._add_image_items(paths)
        if paths:
            self._last_add_dir = str(Path(paths[0]).parent)
        self._update_trim_info_label()
        self._update_status_summary()
        self._warn_unreadable(unreadable)

    def _clear_images(self):
        if self._refuse_while_aligning():
            return
        self.images.clear()
        self.image_list.clear()
        self.current_index = -1
        self.preview.set_overlay_image(None)
        self.lbl_align_status.setText("")
        self._update_trim_info_label()
        self._update_status_summary()

    def _on_image_selected(self, index: int):
        self.current_index = index
        if 0 <= index < len(self.images):
            item = self.images[index]
            # 位置合わせ済みがあればそれを表示、なければ元画像
            if item.aligned_image is not None:
                self.preview.set_overlay_image(item.aligned_image)
            else:
                self.preview.set_overlay_image(item.image)
            self._update_current_detail(item)
        else:
            self.lbl_status_detail.setText("詳細: 画像を選択してください")
            self.lbl_status_detail.setStyleSheet("color: #888;")

    def _format_list_item_text(self, item: ImageItem) -> str:
        """画像リスト表示テキストを生成"""
        if item.aligned_image is None:
            return f"○ {item.name}"
        status = "✓" if item.alignment_success else "⚠"
        method = item.alignment_method if item.alignment_method else "-"
        return f"{status} [{item.alignment_score:.2f}/{method}] {item.name}"

    def _update_list_item(self, index: int):
        """指定行の表示を更新"""
        if not (0 <= index < len(self.images)):
            return
        list_item = self.image_list.item(index)
        if list_item is None:
            return
        list_item.setText(self._format_list_item_text(self.images[index]))

    def _update_current_detail(self, item: ImageItem):
        """選択中画像の詳細を更新"""
        if item.aligned_image is None:
            self.lbl_status_detail.setText("詳細: 未実行")
            self.lbl_status_detail.setStyleSheet("color: #888;")
            return

        method = item.alignment_method or "-"
        match_info = f"{item.alignment_inliers}/{item.alignment_total_matches}" if item.alignment_total_matches > 0 else "-"
        threshold = self.spin_retry_threshold.value() if hasattr(self, "spin_retry_threshold") else 0.6
        if item.alignment_success and item.alignment_score >= threshold:
            color = "#4ade80"
            head = "成功"
        elif item.alignment_success:
            color = "#fbbf24"
            head = "低スコア（再調整推奨）"
        else:
            color = "#f87171"
            head = "要調整"

        detail = f"詳細: {head} / score={item.alignment_score:.2f} / {method} / inlier={match_info}"
        if item.alignment_error:
            detail += f"\n理由: {item.alignment_error}"
        self.lbl_status_detail.setText(detail)
        self.lbl_status_detail.setStyleSheet(f"color: {color};")

    def _update_status_summary(self):
        """全体ステータス表示を更新"""
        total = len(self.images)
        if total == 0:
            self.lbl_status_summary.setText("未実行（差分画像を追加してください）")
            self.lbl_status_summary.setStyleSheet("color: #888;")
            return

        aligned_items = [item for item in self.images if item.aligned_image is not None]
        if not aligned_items:
            self.lbl_status_summary.setText(f"未実行: 0/{total}")
            self.lbl_status_summary.setStyleSheet("color: #fbbf24;")
            return

        success_count = sum(1 for item in aligned_items if item.alignment_success)
        retry_threshold = self.spin_retry_threshold.value() if hasattr(self, "spin_retry_threshold") else 0.6
        # 「低スコアのみ再試行」の対象（_collect_issue_indices）と同じ基準で数える
        # （前はスコアだけを見ていて、しきい値を下げると、失敗した画像を数えていなかった）
        low_score_count = sum(1 for item in aligned_items
                              if not item.alignment_success or item.alignment_score < retry_threshold)
        avg_score = sum(item.alignment_score for item in aligned_items) / len(aligned_items)

        color = "#4ade80" if success_count == len(aligned_items) else "#fbbf24"
        if success_count == 0:
            color = "#f87171"

        self.lbl_status_summary.setText(
            f"実行済み: {len(aligned_items)}/{total} / 成功: {success_count} / 要調整: {low_score_count}\n"
            f"平均スコア: {avg_score:.2f}（再試行しきい値 {retry_threshold:.2f}）"
        )
        self.lbl_status_summary.setStyleSheet(f"color: {color};")

    def _on_retry_threshold_changed(self, value: float):
        self._update_status_summary()
        if 0 <= self.current_index < len(self.images):
            self._update_current_detail(self.images[self.current_index])

    def _start_roi_select(self):
        if self._refuse_while_aligning():
            return
        if self.base_image is None:
            QMessageBox.warning(self, "警告", "先にベース画像を選択してください")
            return
        self.preview.set_roi_mode(True)
        self.statusBar().showMessage("位置合わせ領域をドラッグして選択...")

    def _on_roi_selected(self, x: int, y: int, w: int, h: int):
        self.preview.set_roi_mode(False)

        # 画像の範囲で切ってから、大きさを確かめる（前は順が逆で、画像の外まで引くと
        # 50px 未満の領域が通り、左上の外から引き始めると、領域が右・下へずれていた）
        if self.base_image is not None:
            img_h, img_w = self.base_image.shape[:2]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(img_w, x + w), min(img_h, y + h)
            x, y, w, h = x1, y1, max(0, x2 - x1), max(0, y2 - y1)

        # 最小サイズチェック
        if w < 50 or h < 50:
            QMessageBox.warning(self, "警告", f"領域が小さすぎます（最小50x50px）: {w}x{h}")
            return

        self.roi = (x, y, w, h)
        self.preview.set_roi(x, y, w, h)
        self.lbl_roi.setText(f"({x}, {y}) - {w}x{h}")
        self.lbl_roi.setStyleSheet("color: #00a2e8;")
        self.btn_roi_clear.setEnabled(True)
        self.statusBar().showMessage(f"位置合わせ領域: ({x}, {y}) - {w}x{h}")

    def _on_clear_roi_clicked(self):
        if self._refuse_while_aligning():
            return
        self._clear_roi()

    def _clear_roi(self):
        self.roi = None
        self.preview.clear_roi()
        self.lbl_roi.setText("未設定（全体）")
        self.lbl_roi.setStyleSheet("color: #888;")
        self.btn_roi_clear.setEnabled(False)

    def _set_center_roi(self):
        """顔領域を想定した中央ROIを自動設定"""
        if self._refuse_while_aligning():
            return
        if self.base_image is None:
            QMessageBox.warning(self, "警告", "先にベース画像を選択してください")
            return

        img_h, img_w = self.base_image.shape[:2]
        roi_w = max(50, int(img_w * 0.7))
        roi_h = max(50, int(img_h * 0.7))
        x = max(0, (img_w - roi_w) // 2)
        y = max(0, (img_h - roi_h) // 2)
        self.roi = (x, y, roi_w, roi_h)
        self.preview.set_roi(x, y, roi_w, roi_h)
        self.lbl_roi.setText(f"({x}, {y}) - {roi_w}x{roi_h} [中央自動]")
        self.lbl_roi.setStyleSheet("color: #00a2e8;")
        self.btn_roi_clear.setEnabled(True)
        self.statusBar().showMessage("中央ROIを設定しました。再試行してください。")

    def _collect_issue_indices(self, threshold: Optional[float] = None) -> List[int]:
        """再調整が必要な画像インデックスを収集"""
        if threshold is None:
            threshold = self.spin_retry_threshold.value()

        issue_indices: List[int] = []
        for i, item in enumerate(self.images):
            if item.aligned_image is None:
                issue_indices.append(i)
                continue
            if not item.alignment_success or item.alignment_score < threshold:
                issue_indices.append(i)
        return issue_indices

    def _jump_to_next_issue(self):
        """次の要調整画像へジャンプ"""
        if not self.images:
            QMessageBox.information(self, "情報", "差分画像がありません")
            return

        issue_indices = self._collect_issue_indices()
        if not issue_indices:
            QMessageBox.information(self, "情報", "要調整画像はありません")
            return

        start = self.current_index + 1 if self.current_index >= 0 else 0
        ordered = issue_indices + issue_indices
        target = None
        for idx in ordered:
            if idx >= start:
                target = idx
                break
        if target is None:
            target = issue_indices[0]

        self.image_list.setCurrentRow(target)
        self.statusBar().showMessage(f"要調整画像へ移動: {self.images[target].name}")

    def _align_low_score_only(self):
        """低スコア・失敗画像のみ再試行"""
        if self._refuse_while_aligning():
            return
        if self.base_image is None:
            QMessageBox.warning(self, "警告", "ベース画像を選択してください")
            return

        issue_indices = self._collect_issue_indices(self.spin_retry_threshold.value())
        if not issue_indices:
            QMessageBox.information(self, "情報", "再試行が必要な画像はありません")
            return

        self._start_alignment([self.images[i] for i in issue_indices], "retry")

    def _zoom_in(self):
        self.preview.scale = min(SimplePreviewWidget.MAX_SCALE, self.preview.scale * 1.25)
        self._update_zoom_label()
        self.preview._update_display()

    def _zoom_out(self):
        # 下限は「ウィンドウに合わせる」と同じ（前は 10% で、それより小さく合わせたあとに押すと大きくなった）
        self.preview.scale = max(SimplePreviewWidget.MIN_SCALE, self.preview.scale / 1.25)
        self._update_zoom_label()
        self.preview._update_display()

    def _zoom_fit(self):
        self.preview.fit_to_window()
        self._update_zoom_label()

    def _update_zoom_label(self):
        self.lbl_zoom.setText(f"{int(self.preview.scale * 100)}%")

    def _get_trim_rect(self, target_items: List[ImageItem]) -> Optional[tuple]:
        """指定画像群に対する共通トリミング矩形を計算"""
        if not self.check_auto_trim.isChecked() or self.base_image is None:
            return None

        base_h, base_w = self.base_image.shape[:2]
        valid_masks = [np.full((base_h, base_w), 255, dtype=np.uint8)]

        for item in target_items:
            if item.aligned_image is None:
                continue
            if item.aligned_image.shape[:2] != (base_h, base_w):
                continue
            if item.aligned_valid_mask is not None:
                valid_masks.append(item.aligned_valid_mask)
            else:
                valid_masks.append(np.full((base_h, base_w), 255, dtype=np.uint8))

        return compute_common_valid_rect(valid_masks, margin=self.spin_trim_margin.value())

    def _update_trim_info_label(self):
        """トリミング設定ラベルを更新"""
        if not hasattr(self, "lbl_trim_info"):
            return

        if not self.check_auto_trim.isChecked():
            self.lbl_trim_info.setText("トリミング範囲: OFF")
            self.lbl_trim_info.setStyleSheet("color: #888;")
            return

        aligned_items = [item for item in self.images if item.aligned_image is not None]
        rect = self._get_trim_rect(aligned_items)
        if rect is None:
            self.lbl_trim_info.setText("トリミング範囲: 計算不可")
            self.lbl_trim_info.setStyleSheet("color: #fbbf24;")
            return

        if self.base_image is not None:
            base_h, base_w = self.base_image.shape[:2]
            if rect == (0, 0, base_w, base_h):
                self.lbl_trim_info.setText("トリミング範囲: 全体（余白なし）")
                self.lbl_trim_info.setStyleSheet("color: #4ade80;")
                return

        x, y, w, h = rect
        self.lbl_trim_info.setText(f"トリミング範囲: x={x}, y={y}, w={w}, h={h}")
        self.lbl_trim_info.setStyleSheet("color: #60a5fa;")

    def _create_roi_mask(self) -> Optional[np.ndarray]:
        if self.roi is None or self.base_image is None:
            return None

        x, y, w, h = self.roi
        img_h, img_w = self.base_image.shape[:2]
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        mask[y:y+h, x:x+w] = 255
        return mask

    def _align_current(self):
        if self._refuse_while_aligning():
            return
        if self.base_image is None:
            QMessageBox.warning(self, "警告", "ベース画像を選択してください")
            return

        if self.current_index < 0 or self.current_index >= len(self.images):
            QMessageBox.warning(self, "警告", "画像を選択してください")
            return

        self._start_alignment([self.images[self.current_index]], "current")

    def _align_all(self):
        if self._refuse_while_aligning():
            return
        if self.base_image is None:
            QMessageBox.warning(self, "警告", "ベース画像を選択してください")
            return

        if len(self.images) == 0:
            QMessageBox.warning(self, "警告", "画像を追加してください")
            return

        self._start_alignment(list(self.images), "all")

    # === 位置合わせ（別のスレッド） ===

    def _refuse_while_aligning(self) -> bool:
        """位置合わせの処理中なら、そう知らせて True を返す（呼んだ側は、何もせずに戻る）。

        処理中に、ベース・差分画像・位置合わせ領域を変えたり保存したりすると、結果と入力が
        食い違うので断る。一括と再試行の間は、進捗の窓が窓全体を止めるが、「選択画像を位置合わせ」の
        間と、キャンセルを押してから いまの 1 枚が終わるまでの間は、窓を操作できる。
        """
        if self.align_job is None:
            return False
        self.statusBar().showMessage("位置合わせの処理中です。終わるまでお待ちください")
        return True

    def _start_alignment(self, items: List[ImageItem], kind: str):
        """items の位置合わせを、別のスレッドで始める（kind は AlignJob.kind）"""
        items = [item for item in items if item.image is not None]  # 一覧には読めた画像しか入れないが、念のため
        if not items:
            return
        worker = AlignWorker(self.base_image, self._create_roi_mask(), items)
        worker.item_started.connect(self._on_align_item_started)
        worker.item_done.connect(self._on_align_item_done)
        worker.all_done.connect(self._on_align_all_done)
        self.worker = worker
        self.align_job = AlignJob(kind=kind, items=list(items))

        if kind == "current":
            # 1 枚だけの時は、進捗の窓を出さない（窓は固まらないので、ほかの画像を見ていられる）
            self.statusBar().showMessage(f"位置合わせ中: {items[0].name}")
        else:
            label = "再試行中..." if kind == "retry" else "位置合わせ中..."
            self.progress = QProgressDialog(label, "キャンセル", 0, len(items), self)
            self.progress.setWindowModality(Qt.WindowModality.WindowModal)
            self.progress.setMinimumDuration(0)
            # キャンセルは、この処理のスレッドにだけ伝える（いま位置合わせしている 1 枚が終わったら止まる）
            self.progress.canceled.connect(worker.requestInterruption)
            self.progress.setValue(0)
        worker.start()

    def _on_align_item_started(self, position: int, total: int, name: str):
        if self.align_job is None or self.progress is None:
            return
        prefix = "再試行" if self.align_job.kind == "retry" else "位置合わせ中"
        self.progress.setLabelText(f"{prefix}: {name}")
        # 進捗の窓は窓を止める形（モーダル）なので、setValue の中でイベントが回る。最後に呼ぶ
        self.progress.setValue(position)

    def _on_align_item_done(self, item: ImageItem, outcome: AlignOutcome):
        job = self.align_job
        if job is None:
            return
        item.set_alignment(outcome)
        job.done += 1
        if outcome.success:
            job.succeeded += 1
        index = self._index_of(item)
        if index is not None:
            self._update_list_item(index)
            if index == self.current_index:
                # 選んでいる画像は、結果が出たらすぐ見せる
                self.preview.set_overlay_image(item.aligned_image)
                self._update_current_detail(item)
        # 処理中も窓は描き直されるので、「実行済み」の数も 1 枚ごとに進める（前は窓が止まっていて見えなかった）。
        # トリミング範囲は、全部の有効領域を重ねて計算するので、終わった時に 1 回だけ
        self._update_status_summary()

    def _on_align_all_done(self, done: int, total: int):
        job = self.align_job
        if job is None:
            return
        self.align_job = None
        if self.worker is not None:
            self.worker.wait()  # all_done は run の最後に出すので、すぐに終わる
        if self.progress is not None:
            self.progress.reset()  # 隠す（close は canceled を出すので使わない）
            self.progress.deleteLater()
            self.progress = None
        stopped = done < total

        # 選んでいる画像のプレビューと詳細を、新しい結果に描き直す
        if 0 <= self.current_index < len(self.images):
            current = self.images[self.current_index]
            self.preview.set_overlay_image(current.aligned_image if current.aligned_image is not None else current.image)
            self._update_current_detail(current)
        self._update_trim_info_label()
        self._update_status_summary()

        threshold = self.spin_retry_threshold.value()
        if job.kind == "current":
            if done == 0:
                return
            item = job.items[0]
            success = item.alignment_success
            method = item.alignment_method or "-"
            self.lbl_align_status.setText(
                f"{'成功' if success else '要調整'} (score={item.alignment_score:.2f}, method={method})"
            )
            if success:
                self.lbl_align_status.setStyleSheet("color: #4ade80;")
            elif item.alignment_score >= threshold:
                self.lbl_align_status.setStyleSheet("color: #fbbf24;")
            else:
                self.lbl_align_status.setStyleSheet("color: #f87171;")
            if not success:
                self.statusBar().showMessage("要調整: ROIを顔中心に絞って再試行、または「低スコアのみ再試行」を実行してください")
            else:
                self.statusBar().showMessage("位置合わせ成功")
        elif job.kind == "all":
            if stopped:
                self.statusBar().showMessage(
                    f"一括位置合わせを途中で止めました: {done}/{total}件を処理 / 成功 {job.succeeded}"
                )
                QMessageBox.information(
                    self, "中止", f"一括位置合わせを途中で止めました\n{done}/{total}件を処理し、{job.succeeded}件成功"
                )
            else:
                self.statusBar().showMessage(
                    f"一括位置合わせ完了: 成功 {job.succeeded}/{total} / しきい値 {threshold:.2f}"
                )
                QMessageBox.information(self, "完了", f"一括位置合わせ完了\n{job.succeeded}/{total}件成功")
        else:
            if stopped:
                QMessageBox.information(
                    self, "中止",
                    f"低スコア再試行を途中で止めました\n処理: {done}/{total}\n成功: {job.succeeded}\n"
                    f"しきい値: {threshold:.2f}"
                )
            else:
                QMessageBox.information(
                    self, "完了",
                    f"低スコア再試行完了\n成功: {job.succeeded}/{total}\nしきい値: {threshold:.2f}"
                )

    def _index_of(self, item: ImageItem) -> Optional[int]:
        """一覧の中の item の位置（無ければ None）。同じ名前の別の画像と取り違えないよう、物そのもので探す"""
        for index, candidate in enumerate(self.images):
            if candidate is item:
                return index
        return None

    def _save_current(self):
        if self._refuse_while_aligning():
            return
        if self.current_index < 0 or self.current_index >= len(self.images):
            QMessageBox.warning(self, "警告", "画像を選択してください")
            return

        item = self.images[self.current_index]
        if item.aligned_image is None:
            QMessageBox.warning(self, "警告", "先に位置合わせを実行してください")
            return

        # ベース画像名_連番形式: tomari_01.png, tomari_02.png...
        base_name = Path(self.base_path).stem if self.base_path else "output"
        num = self.current_index + 1
        default_name = f"{base_name}_{num:02d}.png"
        default_path = str(Path(self._last_save_dir) / default_name) if self._last_save_dir else default_name
        path, _ = QFileDialog.getSaveFileName(
            self, "保存先を選択", default_path, "PNG (*.png)"
        )
        if path:
            try:
                # 一括保存と同じ範囲で切る（どの絵も同じ大きさ・同じ位置になるように）
                trim_rect = self._get_trim_rect([i for i in self.images if i.aligned_image is not None])
                if self.check_auto_trim.isChecked() and trim_rect is None:
                    QMessageBox.warning(self, "警告", "トリミング範囲を計算できませんでした。")
                    return

                if trim_rect is not None and self.base_image is not None:
                    base_h, base_w = self.base_image.shape[:2]
                    if item.aligned_image.shape[:2] != (base_h, base_w):
                        QMessageBox.warning(self, "警告", "この画像はベースサイズと異なるためトリミングできません。")
                        return
                    output = crop_image(item.aligned_image, trim_rect)
                else:
                    output = item.aligned_image

                ok = save_image(path, output)
                if not ok:
                    raise RuntimeError("save_image returned False")
                self._last_save_dir = str(Path(path).parent)
                QMessageBox.information(self, "完了", f"保存しました:\n{path}")
            except Exception as e:
                QMessageBox.warning(self, "エラー", f"保存に失敗しました:\n{e}")

    def _save_all(self):
        if self._refuse_while_aligning():
            return
        if self.base_image is None:
            QMessageBox.warning(self, "警告", "ベース画像がありません")
            return

        aligned_count = sum(1 for item in self.images if item.aligned_image is not None)

        if aligned_count == 0:
            QMessageBox.warning(self, "警告", "位置合わせ済みの画像がありません")
            return

        output_dir = QFileDialog.getExistingDirectory(
            self, "保存先フォルダを選択", self._last_save_dir or self._last_base_dir or ""
        )
        if not output_dir:
            return
        self._last_save_dir = output_dir

        output_path = Path(output_dir)
        saved = 0

        # ベース画像名_連番形式
        base_name = Path(self.base_path).stem if self.base_path else "output"

        trim_rect = self._get_trim_rect([item for item in self.images if item.aligned_image is not None])
        if self.check_auto_trim.isChecked() and trim_rect is None:
            QMessageBox.warning(self, "警告", "トリミング範囲を計算できませんでした。")
            return

        base_h, base_w = self.base_image.shape[:2]
        trim_skipped = []

        # 保存する名前: ベース画像を 00、差分画像を 01, 02, 03... とする
        base_filename = f"{base_name}_00.png"
        diff_outputs = [(f"{base_name}_{i + 1:02d}.png", item)
                        for i, item in enumerate(self.images) if item.aligned_image is not None]

        # 既にあるファイルは、確かめてから上書きする。名前が「<ベース名>_NN.png」なので、
        # 前に保存した物や、同じ形の名前の入力画像（いま読み込んでいる元の画像のことも）と重なり得る
        existing = [name for name in [base_filename, *(n for n, _ in diff_outputs)] if (output_path / name).exists()]
        if existing:
            def same_file(a, b):
                return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))

            loaded = [p for p in (self.base_path, *(item.path for item in self.images)) if p]
            originals = [name for name in existing if any(same_file(output_path / name, p) for p in loaded)]
            message = f"以下のファイルが既に存在します:\n{', '.join(existing)}\n\n"
            if originals:
                message += (
                    "このうち、次のファイルは、いま読み込んでいる元の画像です。"
                    f"上書きすると、元の画像が無くなります:\n{', '.join(originals)}\n\n"
                )
            reply = QMessageBox.question(
                self, "確認", message + "上書きしますか？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        # ベース画像を00として保存
        base_output = crop_image(self.base_image, trim_rect) if trim_rect is not None else self.base_image
        if not save_image(str(output_path / base_filename), base_output):
            QMessageBox.warning(self, "エラー", f"{base_filename} の保存に失敗しました")
            return
        saved += 1

        # 差分画像を01, 02, 03...として保存
        for filename, item in diff_outputs:
            save_path = output_path / filename
            output = item.aligned_image
            if trim_rect is not None:
                if item.aligned_image.shape[:2] == (base_h, base_w):
                    output = crop_image(item.aligned_image, trim_rect)
                else:
                    trim_skipped.append(filename)
            if not save_image(str(save_path), output):
                QMessageBox.warning(self, "エラー", f"{filename} の保存に失敗しました")
                return
            saved += 1

        trim_note = ""
        if trim_rect is not None:
            x, y, w, h = trim_rect
            trim_note = f"\n・トリミング: x={x}, y={y}, w={w}, h={h}"
            if trim_skipped:
                trim_note += f"\n・トリミング未適用: {', '.join(trim_skipped)}"

        QMessageBox.information(
            self, "完了",
            f"{saved}件の画像を保存しました:\n{output_dir}\n\n"
            f"・{base_name}_00.png (ベース)\n"
            f"・{base_name}_01.png ～ (差分)"
            f"{trim_note}"
        )

    def _load_settings(self):
        """保存済み設定を読み込む"""
        geometry = self.settings.value("window/geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)

        splitter_sizes = self.settings.value("window/splitter_sizes")
        if splitter_sizes:
            try:
                sizes = [int(v) for v in splitter_sizes]
                if hasattr(self, "main_splitter"):
                    self.main_splitter.setSizes(sizes)
            except Exception:
                pass

        self._last_base_dir = self.settings.value("paths/base_dir", "", type=str)
        self._last_add_dir = self.settings.value("paths/add_dir", "", type=str)
        self._last_save_dir = self.settings.value("paths/save_dir", "", type=str)

        self.check_auto_trim.setChecked(self.settings.value("align/auto_trim", True, type=bool))
        self.spin_trim_margin.setValue(self.settings.value("align/trim_margin", 0, type=int))
        self.spin_retry_threshold.setValue(self.settings.value("align/retry_threshold", 0.6, type=float))

    def _save_settings(self):
        """設定を保存"""
        self.settings.setValue("window/geometry", self.saveGeometry())
        if hasattr(self, "main_splitter"):
            self.settings.setValue("window/splitter_sizes", self.main_splitter.sizes())

        self.settings.setValue("paths/base_dir", self._last_base_dir)
        self.settings.setValue("paths/add_dir", self._last_add_dir)
        self.settings.setValue("paths/save_dir", self._last_save_dir)

        self.settings.setValue("align/auto_trim", self.check_auto_trim.isChecked())
        self.settings.setValue("align/trim_margin", self.spin_trim_margin.value())
        self.settings.setValue("align/retry_threshold", self.spin_retry_threshold.value())

    def closeEvent(self, event):
        # 位置合わせの処理中なら、いま位置合わせしている 1 枚が終わるまで待つ
        # （待たずに閉じると、動いているスレッドが壊されて、アプリの終わりに落ちる）
        if self.worker is not None:
            self.worker.stop_and_wait()
        self.align_job = None  # 外しそこねた知らせが、あとから届いても何もしない
        if self.progress is not None:
            self.progress.reset()
            self.progress = None
        self._save_settings()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    use_japanese_qt_texts(app)  # 確認の窓の「Yes」「No」などを「はい」「いいえ」に
    app.setApplicationName("Simple Aligner")
    app.setStyle("Fusion")

    # ダークテーマ
    app.setStyleSheet("""
        QMainWindow {
            background-color: #1e1e1e;
        }
        QWidget {
            background-color: #252526;
            color: #cccccc;
        }
        QPushButton {
            background-color: #0e639c;
            color: white;
            border: none;
            padding: 5px 15px;
            border-radius: 3px;
        }
        QPushButton:hover {
            background-color: #1177bb;
        }
        QPushButton:pressed {
            background-color: #094771;
        }
        QPushButton:disabled {
            background-color: #3c3c3c;
            color: #666;
        }
        QGroupBox {
            border: 1px solid #3e3e42;
            margin-top: 10px;
            padding-top: 10px;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 5px;
        }
        QListWidget {
            background-color: #1e1e1e;
            border: 1px solid #3e3e42;
        }
        QListWidget::item {
            padding: 5px;
        }
        QListWidget::item:selected {
            background-color: #094771;
        }
        QLabel {
            color: #cccccc;
        }
        QScrollArea {
            background-color: #1e1e1e;
            border: none;
        }
        QStatusBar {
            background-color: #007acc;
            color: white;
        }
        QProgressDialog {
            background-color: #252526;
        }
    """)

    window = SimpleAlignerWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
