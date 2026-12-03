"""
OpenCVユーティリティ
"""
import os
import time
import uuid

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List, Union


def _to_8bit(img: np.ndarray) -> np.ndarray:
    """16bit の画像（ペイントソフトが書き出す 16bit PNG など）を 8bit に直す。

    ほかの深さは、そのまま返す。8bit → 16bit は ×257 なので、その逆を四捨五入で行う。
    """
    if img.dtype == np.uint16:
        return ((img.astype(np.uint32) + 128) // 257).astype(np.uint8)
    return img


def _decode(buf: np.ndarray, flags: int) -> Optional[np.ndarray]:
    """画像のバイト列を読む。空・壊れている・8bit/16bit 以外は None。"""
    if buf.size == 0:  # 0 バイトのファイル（OpenCV は、空のバイト列で例外を出す）
        return None
    try:
        img = cv2.imdecode(buf, flags)
    except cv2.error:
        return None
    if img is None:
        return None
    img = _to_8bit(img)
    if img.dtype != np.uint8:  # 浮動小数の画像など（ツールの選択できる形式では、まず無い）
        return None
    return img


def load_image_as_bgra(path: str) -> np.ndarray:
    """画像をBGRAとして読み込み（アルファなしは255で補完）

    Args:
        path: 画像ファイルパス

    Returns:
        BGRA画像 (uint8)。16bit の画像は 8bit に直す
    """
    # 日本語パス対応: np.fromfile + imdecode
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except (OSError, IOError) as e:
        raise ValueError(f"Failed to load image: {path}") from e
    img = _decode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to load image: {path}")

    if img.ndim == 2:  # グレースケール
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:  # BGR（アルファなし）
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        img[:, :, 3] = 255  # 不透明アルファ
    elif img.shape[2] == 4:  # BGRA
        pass  # そのまま
    else:
        raise ValueError(f"Unsupported image format: {img.shape}")
    
    return img


def bgra_to_qimage(bgra: np.ndarray) -> 'QImage':
    """BGRA→QImage（Format_RGBA8888、ストレートアルファ）
    
    Args:
        bgra: BGRA画像 (uint8)
        
    Returns:
        QImage (RGBA8888形式)
    """
    from PySide6.QtGui import QImage
    
    rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
    h, w, ch = rgba.shape
    return QImage(rgba.data, w, h, w * ch, QImage.Format.Format_RGBA8888).copy()


def load_image(filepath: str, flags: int = cv2.IMREAD_UNCHANGED) -> Optional[np.ndarray]:
    """
    画像を読み込み

    Args:
        filepath: ファイルパス
        flags: OpenCV読み込みフラグ

    Returns:
        画像配列（uint8。16bit の画像は 8bit に直す）、失敗時はNone
    """
    path = Path(filepath)
    if not path.exists():
        print(f"File not found: {filepath}")
        return None

    # 日本語パス対応: np.fromfile + imdecode
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except (OSError, IOError) as e:
        print(f"Failed to read file: {filepath} ({e})")
        return None
    image = _decode(buf, flags)
    if image is None:
        print(f"Failed to load image: {filepath}")
        return None

    return image


def save_image(filepath: str, image: np.ndarray) -> bool:
    """
    画像を保存

    書き終えてから置き換えるので、途中で失敗しても（容量不足など）、前からあるファイルは残る。
    前は保存先へじかに書いていたので、上書きを認めたあとで失敗すると、前のファイルが
    途中で切れた物になっていた（読み込んでいる元の画像を上書きする時は、元の画像を失った）。

    Args:
        filepath: ファイルパス
        image: 画像配列

    Returns:
        成功時True
    """
    try:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        # 日本語パス対応: imencode してから、Python のファイルとして書く
        ext = path.suffix.lower()
        if ext in ('.jpg', '.jpeg'):
            ext = '.jpg'
        elif ext == '':
            # 拡張子なしの場合は.pngを付与
            ext = '.png'
            path = path.with_suffix('.png')
        success, buf = cv2.imencode(ext, image)
        if not success:
            return False
        # 符号化した中身を、写しを作らずに書く（tobytes() は同じ大きさの写しをもう 1 つ作るので、
        # 大きな画像では、保存の時のメモリが出力の大きさの分だけ増える）
        _write_file_replacing(path, memoryview(buf).cast("B"))
        return True
    except Exception as e:
        print(f"Save error: {e}")
        return False


def _write_file_replacing(path: Path, data: Union[bytes, memoryview]) -> None:
    """data（bytes か memoryview）を path に書く。同じフォルダの一時ファイルに書き終えてから、path と置き換える。

    - 書いている途中で失敗しても、path にあった前のファイルは、そのまま残る（一時ファイルは消す）。
    - 閉じる時の失敗（最後の書き出しで容量が足りない等）も、例外として知らせる。numpy の tofile は、
      閉じる時の失敗を見ない（npy_3kcompat.h で fclose の戻り値を捨てている）ので使わない。
    - 置き換える前に、ディスクまで書き出す（fsync）。置き換えた直後の停電などで、
      中身の無いファイルが残らないように。
    """
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    file = open(temporary, "xb")  # x: 同じ名前の物があれば、上書きせずに失敗する（消すのは自分が作った物だけ）
    try:
        with file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        _replace_with_retry(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _replace_with_retry(source: Path, target: Path, attempts: int = 5) -> None:
    """os.replace を、PermissionError の時だけ、少し待って何回か試す（合わせて 0.5 秒まで）。

    Windows では、ウイルス対策・検索の索引・クラウド同期などが、書いたばかりのファイルや
    置き換える先を一瞬開いていると、置き換えが PermissionError（WinError 5 / 32）になることがある。
    それでも置き換えられない時は、例外を出す（前からあるファイルは、そのまま残る）。
    """
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def premultiply_alpha(bgra: np.ndarray) -> np.ndarray:
    """ストレートアルファの BGRA (uint8) を、色にアルファを掛けた形（uint8、色×α/255）にする。

    補間・縮小の前に使う。ストレートアルファのまま補間すると、透明な所（ふつうは黒）の色が
    混ざって、輪郭や画像の縁が黒ずむ。OpenCV の mRGBA 変換を使う（3 つの色に同じ α を掛けるので、
    BGRA の並びでも同じ）。不透明な画素（α=255）は変わらない。8bit のままなので、α の小さい画素では
    色が少しずれるが、重ねた見た目の差は 2 段ほどまで（そのまま補間すると、60 段ほど黒ずんだ）。
    """
    return cv2.cvtColor(bgra, cv2.COLOR_RGBA2mRGBA)


def unpremultiply_alpha(premultiplied: np.ndarray) -> np.ndarray:
    """premultiply_alpha の逆。補間・縮小したあとの物を、アルファで割って、ストレートの BGRA (uint8) に戻す。

    アルファが 0 の画素は、色も 0（透明の黒）になる（compositor.composite と同じ）。
    """
    return cv2.cvtColor(premultiplied, cv2.COLOR_mRGBA2RGBA)


def resize_bgra(image: np.ndarray, size: Tuple[int, int], interpolation: int = cv2.INTER_AREA) -> np.ndarray:
    """画像の大きさを変える（size は (幅, 高さ)）。

    BGRA（ストレートアルファ）は、色にアルファを掛けてから変える。そのまま変えると、透明な所の色
    （ふつうは黒）が混ざって、輪郭が黒ずむ。アルファの無い画像は、そのまま cv2.resize に渡す。
    同じ大きさなら、コピーを返す（掛けて戻すと、8bit の丸めで、ほとんど透明な画素の色が少し変わるので）。
    """
    if (image.shape[1], image.shape[0]) == tuple(size):
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 4:
        return unpremultiply_alpha(cv2.resize(premultiply_alpha(image), size, interpolation=interpolation))
    return cv2.resize(image, size, interpolation=interpolation)


def compute_common_valid_rect(
    valid_masks: List[np.ndarray],
    margin: int = 0
) -> Optional[Tuple[int, int, int, int]]:
    """有効領域マスク群の共通部分に収まる矩形を計算

    どの画像でも有効な画素（共通部分）だけでできた矩形のうち、いちばん広い物に、マージンを足して返す。
    マージン 0 なら、矩形の中に無効な画素（位置合わせで生じた空白）は無い。
    前は共通部分の外接矩形を返していたので、回転を含む位置合わせでは、四隅に空白の三角形が残っていた。
    平行移動だけなら、共通部分そのものが矩形なので、前と同じ矩形になる。

    Args:
        valid_masks: 2Dマスクのリスト（255=有効）
        margin: 矩形に追加する外側マージン（px）。足した所には、空白が入ることがある

    Returns:
        (x, y, w, h)。共通領域がない場合はNone。
    """
    normalized_masks = [m for m in valid_masks if m is not None and m.ndim == 2]
    if not normalized_masks:
        return None

    ref_h, ref_w = normalized_masks[0].shape[:2]
    common = np.ones((ref_h, ref_w), dtype=bool)

    for mask in normalized_masks:
        if mask.shape[:2] != (ref_h, ref_w):
            return None
        common &= mask > 0

    rect = _largest_rect_inside(common)
    if rect is None:
        return None
    x, y, width, height = rect

    margin = max(0, int(margin))
    x_min = max(0, x - margin)
    y_min = max(0, y - margin)
    x_max = min(ref_w - 1, x + width - 1 + margin)
    y_max = min(ref_h - 1, y + height - 1 + margin)

    return (x_min, y_min, x_max - x_min + 1, y_max - y_min + 1)


def _largest_rect_inside(valid: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """valid（bool の 2D）の True だけでできた矩形のうち、いちばん広い物 (x, y, w, h)。無ければ None。

    行ごとに、True が続く区間 [left, right] を 1 つ決める（ふつうは、その行の最初から最後の True まで。
    途中に False がある行だけ、いちばん長い区間）。上の行を 1 つ決めるたびに、下へ向かって left の最大と
    right の最小を積み上げると、その高さで取れる幅が分かる。区間の中は全部 True なので、返す矩形は
    必ず True だけでできている。位置合わせで作るマスク（長方形を写した四角形の重なり）は、どの行も
    True が 1 続きなので、いちばん広い矩形が求まる。手間は、短い辺の長さの 2 乗くらい。
    """
    if valid.shape[0] > valid.shape[1]:
        # 行の少ない向きで回す（縦長の画像は、縦横を入れ替えて求めて、戻す）
        rect = _largest_rect_inside(valid.T)
        if rect is None:
            return None
        x, y, width, height = rect
        return (y, x, height, width)

    rows, cols = valid.shape
    has_any = valid.any(axis=1)
    if not has_any.any():
        return None
    left = np.argmax(valid, axis=1)
    right = cols - 1 - np.argmax(valid[:, ::-1], axis=1)
    gapped = has_any & (valid.sum(axis=1) != right - left + 1)
    for row in np.flatnonzero(gapped):
        left[row], right[row] = _longest_run(valid[row])
    left = np.where(has_any, left, cols)  # True の無い行は、そこを含む幅が 0 以下になるように
    right = np.where(has_any, right, -1)

    best_area, best = 0, None
    for top in np.flatnonzero(has_any):
        if (right[top] - left[top] + 1) * (rows - top) <= best_area:
            continue  # この行から下を全部使っても、いままでの最大に届かない
        lo = np.maximum.accumulate(left[top:])
        hi = np.minimum.accumulate(right[top:])
        widths = hi - lo + 1  # 下へ行くほど狭くなる一方
        usable = int(np.argmax(widths <= 0)) if widths[-1] <= 0 else widths.size
        areas = widths[:usable] * np.arange(1, usable + 1)
        k = int(np.argmax(areas))
        if areas[k] > best_area:
            best_area = int(areas[k])
            best = (int(lo[k]), int(top), int(widths[k]), k + 1)
    return best


def _longest_run(row: np.ndarray) -> Tuple[int, int]:
    """bool の 1 行で、True がいちばん長く続く区間 [start, end]（行に True が 1 つはあること）"""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))))
    starts, ends = edges[0::2], edges[1::2] - 1
    longest = int(np.argmax(ends - starts))
    return int(starts[longest]), int(ends[longest])


def crop_image(image: np.ndarray, rect: Tuple[int, int, int, int]) -> np.ndarray:
    """画像を矩形で切り抜く"""
    x, y, w, h = rect
    img_h, img_w = image.shape[:2]

    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(img_w, x1 + int(w))
    y2 = min(img_h, y1 + int(h))

    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"Invalid crop rect: {rect} for image size {img_w}x{img_h}")

    return image[y1:y2, x1:x2].copy()


def convert_to_qimage(image: np.ndarray) -> 'QImage':
    """
    OpenCV画像をPySide6 QImageに変換
    
    Args:
        image: BGRまたはBGRA画像
    
    Returns:
        QImage
    """
    from PySide6.QtGui import QImage
    
    if len(image.shape) == 2:
        # グレースケール
        height, width = image.shape
        bytes_per_line = width
        return QImage(image.data, width, height, bytes_per_line, QImage.Format.Format_Grayscale8).copy()
    
    height, width, channels = image.shape
    
    if channels == 3:
        # BGR -> RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        bytes_per_line = 3 * width
        return QImage(rgb_image.data, width, height, bytes_per_line, QImage.Format.Format_RGB888).copy()
    
    elif channels == 4:
        # BGRA -> RGBA
        rgba_image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
        bytes_per_line = 4 * width
        return QImage(rgba_image.data, width, height, bytes_per_line, QImage.Format.Format_RGBA8888).copy()
    
    else:
        raise ValueError(f"Unsupported channel count: {channels}")


def create_checkerboard(size: Tuple[int, int], 
                        checker_size: int = 20,
                        color1: Tuple[int, int, int] = (200, 200, 200),
                        color2: Tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
    """
    チェッカーボードパターンを作成（透明背景プレビュー用）
    """
    h, w = size
    # 1 マスを 1 画素にした小さな市松（端数のマスも数える）を作って、checker_size 倍に引き伸ばす
    rows = -(-h // checker_size)
    cols = -(-w // checker_size)
    first = ((np.arange(rows)[:, np.newaxis] + np.arange(cols)[np.newaxis, :]) % 2 == 0)[:, :, np.newaxis]
    blocks = np.where(first, np.array(color1, dtype=np.uint8), np.array(color2, dtype=np.uint8))
    board = np.repeat(np.repeat(blocks, checker_size, axis=0), checker_size, axis=1)
    return np.ascontiguousarray(board[:h, :w])


def composite_on_checkerboard(image: np.ndarray, checker_size: int = 20) -> np.ndarray:
    """表示用: BGRA（ストレートアルファ）を、チェッカーボードの上に重ねた BGR にする。

    透明な所・半透明の輪郭が、保存される画像のとおりに見えるように（前はアルファを捨てていたので、
    透明な所が、そこに残っている色（ふつうは黒）で塗られて見えていた）。表示だけに使い、
    保存する画像は変えない。アルファの無い画像は、そのまま（コピーを）返す。

    「色×α」と「チェッカーボード×(1-α)」を 8bit の整数のまま足す（正確な値との差は 1 段ほどまで）。
    float で計算するより 10 倍ほど速い（2048x2048 で 30ms ほど）。
    """
    if image.ndim != 3 or image.shape[2] != 4:
        return image.copy()
    alpha = cv2.extractChannel(image, 3)
    if alpha.min() == 255:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    foreground = cv2.cvtColor(premultiply_alpha(image), cv2.COLOR_BGRA2BGR)
    transparency = cv2.merge([cv2.bitwise_not(alpha)] * 3)  # 255 - α
    background = cv2.multiply(create_checkerboard(image.shape[:2], checker_size), transparency, scale=1.0 / 255)
    return cv2.add(foreground, background)
