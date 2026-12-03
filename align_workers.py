"""
位置合わせを、窓とは別のスレッドで行う物（Mask Composer・Parts Mixer・SimpleAligner で使う）。

どれも窓の物（ウィジェットや、窓が持つ項目）には触らず、始める時に受け取った画像だけを使い、
結果はシグナルで窓に返す（受け取った窓の側で、自分の項目に入れる）。

- align_to_base: 1 枚をベースに合わせる。どのツールも、この同じ計算で合わせる
- SliceAlignWorker: 表情シートを NxN に分け、左上のコマに残りのコマを合わせる（Mask Composer・Parts Mixer）
- AlignWorker: 読み込んだ画像を、1 枚ずつベースに合わせる（SimpleAligner）
- StoppableWorker: 上の 2 つの元。窓を閉じる時に、止めて待つ（stop_and_wait）

前は SliceAlignWorker が Mask Composer の中にあり、Parts Mixer は別のツールのファイルからそれを
借りていた。SimpleAligner は、同じ止め方と 1 枚の合わせ方を、別に書いていた。
"""
import warnings
from dataclasses import dataclass
from typing import List, Optional, Sequence

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from aligner import Aligner, AlignConfig
from cv2_utils import resize_bgra


@dataclass
class AlignOutcome:
    """1 枚の位置合わせの結果"""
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
                  roi_mask: Optional[np.ndarray] = None) -> AlignOutcome:
    """image を base_image に位置合わせする。窓の物には触らないので、別のスレッドから呼べる。

    BGRA はそのまま渡してよい（特徴点はグレーにして探す。アルファは使わない）。合わせた画像は
    base_image と同じ大きさになり、valid_mask は元の画像が写った所（255）を表す。
    """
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


class StoppableWorker(QThread):
    """止めて待てる、位置合わせのスレッドの元。

    窓へ知らせるシグナルの名前を RESULT_SIGNALS に並べる（stop_and_wait が外す）。知らせの名前は、
    QThread がもともと持つ finished（スレッドが終わった合図）とは別にする（同じ名前で上書きしない）。
    止める合図（requestInterruption）は、1 枚ごとに見る。
    """
    RESULT_SIGNALS: Sequence[str] = ()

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
            for name in self.RESULT_SIGNALS:
                getattr(self, name).disconnect()
        self.wait()


@dataclass
class SliceItem:
    """分割画像アイテム"""
    index: int
    image: np.ndarray
    aligned_image: Optional[np.ndarray] = None
    valid_mask: Optional[np.ndarray] = None  # 255=有効領域
    alignment_success: bool = False
    alignment_score: float = 0.0
    is_base: bool = False


def slice_image_nxn(image: np.ndarray, n: int) -> List[np.ndarray]:
    """画像を NxN に分ける（左上から右へ、行ごとに並べる）。割り切れない端数は、最後の行と列に含める"""
    h, w = image.shape[:2]
    rows, cols = n, n

    cell_h = h // rows
    cell_w = w // cols

    # 端数計算
    extra_h = h - (cell_h * rows)
    extra_w = w - (cell_w * cols)

    slices = []
    for row in range(rows):
        for col in range(cols):
            y1 = row * cell_h
            x1 = col * cell_w

            # 最後の行/列は端数を含める
            if row == rows - 1:
                y2 = y1 + cell_h + extra_h
            else:
                y2 = y1 + cell_h

            if col == cols - 1:
                x2 = x1 + cell_w + extra_w
            else:
                x2 = x1 + cell_w

            piece = image[y1:y2, x1:x2].copy()
            slices.append(piece)

    return slices


class SliceAlignWorker(StoppableWorker):
    """NxNスライス＆位置合わせワーカースレッド（Mask Composer・Parts Mixer）

    結果は completed で知らせる。
    """
    progress = Signal(int, str)  # (進捗%, メッセージ)
    completed = Signal(tuple)    # (job_id, SliceItemリスト)
    error = Signal(str)
    RESULT_SIGNALS = ("progress", "completed", "error")

    def __init__(self, image: np.ndarray, job_id: int, grid_size: int = 2, parent=None):
        super().__init__(parent)
        self.image = image
        self.job_id = job_id
        self.grid_size = grid_size  # 2 for 2x2, 3 for 3x3
        self.aligner = Aligner(AlignConfig())

    def run(self):
        try:
            # Step 1: Slice (NxN)
            self.progress.emit(10, f"画像を分割中（{self.grid_size}x{self.grid_size}）...")
            slices = slice_image_nxn(self.image, self.grid_size)

            expected_count = self.grid_size * self.grid_size
            if len(slices) != expected_count:
                self.error.emit(f"{self.grid_size}x{self.grid_size} の分割に失敗しました")
                return

            # Step 2: base_size決定
            base_size = (slices[0].shape[1], slices[0].shape[0])  # (width, height)

            # Step 3: Resize（端数ピースをbase_sizeに統一。アルファを掛けてから変えて、輪郭を黒ずませない）
            self.progress.emit(20, "サイズ調整中...")
            for i in range(1, len(slices)):
                if slices[i].shape[:2] != slices[0].shape[:2]:
                    slices[i] = resize_bgra(slices[i], base_size, interpolation=cv2.INTER_LINEAR)

            # SliceItemリスト作成
            items: List[SliceItem] = []

            # ベースピース（index=0）
            base_item = SliceItem(
                index=0,
                image=slices[0],
                aligned_image=slices[0].copy(),
                valid_mask=np.full(slices[0].shape[:2], 255, dtype=np.uint8),
                alignment_success=True,
                alignment_score=1.0,
                is_base=True
            )
            items.append(base_item)

            # Step 4: Align（各差分ピースを位置合わせ。SimpleAligner と同じ計算）
            total_diff = len(slices) - 1
            for i in range(1, len(slices)):
                if self.isInterruptionRequested():
                    self.error.emit("キャンセルされました")
                    return

                progress_pct = 20 + int(70 * i / total_diff)
                self.progress.emit(progress_pct, f"位置合わせ中... ({i}/{total_diff})")

                outcome = align_to_base(self.aligner, slices[0], slices[i])
                items.append(SliceItem(
                    index=i,
                    image=slices[i],
                    aligned_image=outcome.aligned_image,
                    valid_mask=outcome.valid_mask,
                    alignment_success=outcome.success,
                    alignment_score=outcome.score,
                ))

            # 最後の 1 枚の処理中に押されたキャンセルも、ほかの時と同じく扱う
            if self.isInterruptionRequested():
                self.error.emit("キャンセルされました")
                return

            self.progress.emit(100, "完了")
            self.completed.emit((self.job_id, items))

        except Exception as e:
            self.error.emit(f"エラー: {str(e)}")


class AlignWorker(StoppableWorker):
    """読み込んだ画像を、1 枚ずつベースに合わせる（SimpleAligner）。

    前は窓のスレッドで位置合わせしていたので、その間は窓が固まり、進み具合も 1 枚ごとにしか
    変わらなかった。items には、image（画像）と name（名前）を持つ物を渡す。窓の物には触らず、
    始める時に受け取った画像だけを使う。1 枚ごとの結果を item_done で窓に返し（窓の側で項目に入れる）、
    最後に all_done で知らせる。止める合図は 1 枚ごとに見るので、いま位置合わせしている 1 枚が
    終わったところで止まる。
    """
    item_started = Signal(int, int, str)  # (何枚目か（0 から）, 全部の枚数, 画像の名前)
    item_done = Signal(object, object)    # (items の 1 つ, AlignOutcome)
    all_done = Signal(int, int)           # (位置合わせした枚数, 全部の枚数)
    RESULT_SIGNALS = ("item_started", "item_done", "all_done")

    def __init__(self, base_image: np.ndarray, roi_mask: Optional[np.ndarray], items: Sequence, parent=None):
        super().__init__(parent)
        self.base_image = base_image
        self.roi_mask = roi_mask
        # 画像と名前は、ここ（窓のスレッド）で受け取っておく。別のスレッドから items を読まない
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
