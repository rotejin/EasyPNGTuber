"""
位置合わせプロセッサー
ORB特徴点マッチングで画像の位置ずれを補正
"""
import cv2
import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass

from cv2_utils import premultiply_alpha, unpremultiply_alpha


@dataclass
class AlignConfig:
    """位置合わせ設定"""
    # ORBパラメータ
    orb_n_features: int = 5000
    orb_scale_factor: float = 1.2
    orb_n_levels: int = 8
    
    # RANSACパラメータ
    ransac_threshold: float = 3.0
    ransac_max_iters: int = 2000
    ransac_confidence: float = 0.99
    min_inliers: int = 10
    
    # 成功判定
    success_score_threshold: float = 0.6
    warning_score_threshold: float = 0.3
    
    # 変換制限
    max_rotation_deg: float = 30.0
    max_scale: float = 1.2
    min_scale: float = 0.8


class Aligner:
    """画像位置合わせクラス"""
    
    def __init__(self, config: Optional[AlignConfig] = None):
        self.config = config or AlignConfig()
    
    def align(self, base_image: np.ndarray, target_image: np.ndarray,
              base_mask: Optional[np.ndarray] = None) -> dict:
        """
        位置合わせを実行（ORB特徴点マッチング）

        Args:
            base_image: ベース画像（BGRまたはグレースケール）
            target_image: 位置合わせ対象画像
            base_mask: ベース画像用ROIマスク（白=255の領域で特徴点検出）
                       ※ターゲット画像は全体から検出（座標系が異なるため）

        Returns:
            結果辞書
        """
        # グレースケール化
        base_gray = self._to_grayscale(base_image)
        target_gray = self._to_grayscale(target_image)

        return self._align_orb(base_gray, target_gray, base_mask)

    def _to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """グレースケール変換"""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
    
    def _align_orb(self, base_gray: np.ndarray,
                   target_gray: np.ndarray,
                   base_mask: Optional[np.ndarray] = None) -> dict:
        """ORBで位置合わせ"""
        try:
            # ORB検出器
            orb = cv2.ORB_create(
                nfeatures=self.config.orb_n_features,
                scaleFactor=self.config.orb_scale_factor,
                nlevels=self.config.orb_n_levels,
                edgeThreshold=31,
                patchSize=31
            )

            # 特徴点検出（baseのみマスク適用、targetは全体から検出）
            kp1, des1 = orb.detectAndCompute(base_gray, base_mask)
            kp2, des2 = orb.detectAndCompute(target_gray, None)
            
            if des1 is None or des2 is None:
                return self._error_result("ORB特徴点検出失敗")
            
            if len(kp1) < self.config.min_inliers or len(kp2) < self.config.min_inliers:
                return self._error_result("ORB特徴点が不足")
            
            # マッチング（相互チェック）
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = matcher.match(des1, des2)
            matches = sorted(matches, key=lambda x: x.distance)
            
            if len(matches) < self.config.min_inliers:
                return self._error_result("ORBマッチが不足")
            
            # 上位100マッチを使用
            good_matches = matches[:min(100, len(matches))]
            
            # 変換行列推定
            return self._estimate_transform(kp1, kp2, good_matches, "ORB")
            
        except Exception as e:
            return self._error_result(f"ORBエラー: {str(e)}")
    
    def _estimate_transform(self, kp1, kp2, matches, method: str) -> dict:
        """変換行列を推定"""
        # 対応点を抽出
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        
        # アフィン変換推定（RANSAC）
        matrix, mask = cv2.estimateAffinePartial2D(
            dst_pts, src_pts,  # target -> base
            method=cv2.RANSAC,
            ransacReprojThreshold=self.config.ransac_threshold,
            maxIters=self.config.ransac_max_iters,
            confidence=self.config.ransac_confidence
        )
        
        if matrix is None:
            return self._error_result("変換行列推定失敗")
        
        # インライアー数
        inliers = np.sum(mask) if mask is not None else 0
        total_matches = len(matches)
        
        # 変換パラメータ分解
        transform_info = self._decompose_matrix(matrix)
        
        # 制限チェック
        if not self._check_transform_limits(transform_info):
            return self._error_result("変換パラメータが制限を超過")
        
        # スコア計算
        score = self._calculate_score(inliers, total_matches, matrix, src_pts, dst_pts, mask)
        
        # 成功判定
        success = score >= self.config.success_score_threshold
        warning = self.config.warning_score_threshold <= score < self.config.success_score_threshold
        
        return {
            'success': success,
            'warning': warning and not success,
            'score': score,
            'method': method,
            'inliers': int(inliers),
            'total_matches': total_matches,
            'matrix': matrix,
            'transform': transform_info,
            'error_message': ''
        }
    
    def _decompose_matrix(self, matrix: np.ndarray) -> dict:
        """変換行列を分解"""
        # 簡易分解（厳密な分解は複雑なので近似）
        a, b, tx = matrix[0]
        c, d, ty = matrix[1]
        
        # スケール（近似）
        scale_x = np.sqrt(a**2 + b**2)
        scale_y = np.sqrt(c**2 + d**2)
        scale = (scale_x + scale_y) / 2
        
        # 回転（近似）
        rotation = np.arctan2(b, a) * 180 / np.pi
        
        return {
            'translation': [float(tx), float(ty)],
            'rotation_deg': float(rotation),
            'scale': float(scale)
        }
    
    def _check_transform_limits(self, transform: dict) -> bool:
        """変換パラメータが制限内かチェック"""
        rotation = abs(transform['rotation_deg'])
        scale = transform['scale']
        
        if rotation > self.config.max_rotation_deg:
            return False
        if scale < self.config.min_scale or scale > self.config.max_scale:
            return False
        return True
    
    def _calculate_score(self, inliers: int, total: int, matrix: np.ndarray,
                        src_pts, dst_pts, mask) -> float:
        """整合性スコアを計算"""
        if total == 0:
            return 0.0
        
        # 基本スコア：インライアー率
        base_score = inliers / total
        
        # 再投影誤差で補正
        if mask is not None and inliers > 0:
            inlier_src = src_pts[mask.ravel() == 1]
            inlier_dst = dst_pts[mask.ravel() == 1]
            
            # 変換適用
            transformed = cv2.transform(inlier_dst, matrix)
            errors = np.linalg.norm(inlier_src - transformed, axis=2)
            median_error = np.median(errors)
            
            # 誤差が小さいほどスコア向上（0-1pxで1.0、10pxで0.5）
            error_factor = max(0.5, 1.0 - median_error / 20.0)
        else:
            error_factor = 0.5
        
        score = base_score * error_factor
        return min(1.0, max(0.0, score))
    
    def _error_result(self, message: str, retry_recommended: bool = False) -> dict:
        """エラー結果を生成"""
        return {
            'success': False,
            'warning': False,
            'score': 0.0,
            'method': '',
            'inliers': 0,
            'total_matches': 0,
            'matrix': None,
            'transform': None,
            'error_message': message,
            'retry_recommended': retry_recommended
        }
    
    def apply_transform(self, image: np.ndarray, matrix: np.ndarray,
                       output_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """変換を適用"""
        if output_size is None:
            output_size = (image.shape[1], image.shape[0])

        # アルファチャンネル対応
        is_bgra = len(image.shape) == 3 and image.shape[2] == 4
        if is_bgra and not _moves_whole_pixels(matrix, output_size):
            # BGRA（ストレートアルファ）は、色にアルファを掛けてから補間する。そのまま補間すると、
            # 透明な所（ふつうは黒）や外側の空白の色が混ざって、輪郭や画像の縁が黒ずんでいた
            warped = cv2.warpAffine(
                premultiply_alpha(image), matrix, output_size,
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0)
            )
            return unpremultiply_alpha(warped)

        # BGR と、整数 px だけ動かす BGRA（ずれていないピースなど）。整数 px の移動では、どの画素も
        # 元の 1 画素の写しで隣と混ざらないので、そのまま写す（前と同じ結果）。アルファを掛けて戻すと、
        # 8bit の丸めで、ほとんど透明な画素の色が少し変わってしまう
        return cv2.warpAffine(
            image, matrix, output_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0) if is_bgra else (0, 0, 0)
        )

    def apply_transform_with_mask(
        self,
        image: np.ndarray,
        matrix: np.ndarray,
        output_size: Optional[Tuple[int, int]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """変換結果と有効領域マスクを返す

        有効領域マスクは、変換後に「元画像の画素だけから補間された領域」（外側の空白が
        少しも混ざっていない所）を255で表す。画像と同じ補間（INTER_LINEAR）で写して、
        255 のまま残った所だけを有効にする。前は最近傍（INTER_NEAREST）で写していたので、
        小数の移動で外側の空白と半分ほど混ざった縁の 1 列（半透明で暗い）まで有効になり、
        自動トリミングのあとにも残っていた。
        """
        if output_size is None:
            output_size = (image.shape[1], image.shape[0])

        transformed = self.apply_transform(image, matrix, output_size)

        source_h, source_w = image.shape[:2]
        source_valid = np.full((source_h, source_w), 255, dtype=np.uint8)
        warped_valid = cv2.warpAffine(
            source_valid, matrix, output_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )
        valid_mask = np.where(warped_valid == 255, 255, 0).astype(np.uint8)

        return transformed, valid_mask


def _moves_whole_pixels(matrix: np.ndarray, output_size: Tuple[int, int]) -> bool:
    """warpAffine で matrix を使った時、出力のどの画素も、元の画素をちょうど指すか（整数 px の平行移動だけか）。

    位置合わせでずれていなかったピースの行列は、単位行列か、1e-14 ほどの誤差のある単位行列になる
    （estimateAffinePartial2D の計算の誤差）。warpAffine は逆行列で元の座標を求めるので、逆行列で、
    出力の範囲のずれが 1/1000 px 未満かを見る（それなら、補間しても元の画素の写しになる）。
    """
    forward = np.asarray(matrix, dtype=np.float64)
    if forward.shape != (2, 3) or not np.isfinite(forward).all():
        return False
    inverse = cv2.invertAffineTransform(forward)
    width, height = output_size
    # ずれは座標の一次式なので、出力の隅で最も大きくなる
    span = np.array([max(width - 1, 0), max(height - 1, 0)], dtype=np.float64)
    drift = np.abs(inverse[:, :2] - np.eye(2)) @ span + np.abs(inverse[:, 2] - np.round(inverse[:, 2]))
    return bool((drift < 1e-3).all())
