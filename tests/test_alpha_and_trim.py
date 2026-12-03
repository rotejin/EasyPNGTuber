"""透明な画像の補間と、位置合わせ余白の自動トリミングを見張るテスト（画面なし）。

    uv run python -m unittest discover -s tests -v

- 位置合わせ（warpAffine）と GridTiler の縮小が、ストレートアルファの BGRA をそのまま補間していたので、
  透明な所（ふつうは黒）の色が混ざって、輪郭や画像の縁が黒ずんでいた。
- 自動トリミングは、有効領域の共通部分の外接矩形で切っていたので、回転を含む位置合わせでは、
  四隅に空白の三角形が残っていた。
- 有効領域を最近傍で写していたので、小数の移動で外側の空白と混ざった縁の 1 列（半透明で暗い）まで
  有効になり、トリミングのあとにも残っていた。
- 合成（Compositor.composite）が切り捨てで uint8 に戻していたので、同じ色どうしを重ねても
  1 段暗くなることがあった。
"""
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import cv2_utils  # noqa: E402
from aligner import Aligner  # noqa: E402
from compositor import Compositor  # noqa: E402

RED = (0, 0, 255)  # BGR


def red_on_transparent(height=50, width=100, split=50):
    """左が不透明の赤、右が透明の黒（0,0,0,0）の BGRA。"""
    image = np.zeros((height, width, 4), np.uint8)
    image[:, :split] = (*RED, 255)
    return image


def over_white(pixel):
    """BGRA の 1 画素を、白の上に重ねた色（BGR）。"""
    alpha = pixel[3] / 255.0
    return tuple(round(float(pixel[i]) * alpha + 255 * (1 - alpha)) for i in range(3))


def opaque_noise(height, width, channels=4, seed=0):
    picture = np.random.default_rng(seed).integers(0, 256, (height, width, channels), dtype=np.uint8)
    if channels == 4:
        picture[:, :, 3] = 255
    return picture


class PremultipliedInterpolationTest(unittest.TestCase):

    def test_moving_half_a_pixel_keeps_the_edge_red(self):
        moved = Aligner().apply_transform(red_on_transparent(), np.float32([[1, 0, 0.5], [0, 1, 0]]), (100, 50))
        edge = moved[25, 50]
        self.assertTrue(0 < edge[3] < 255, edge)
        self.assertEqual(tuple(int(v) for v in edge[:3]), RED, "半透明の縁の色が、黒と混ざって暗くなった")
        # 白の上に重ねると、赤と白の中間（前は (127, 127, 191) と、くすんだ色になった）
        b, g, r = over_white(edge)
        self.assertEqual(r, 255)
        self.assertAlmostEqual(b, 128, delta=1)
        self.assertAlmostEqual(g, 128, delta=1)

    def test_fully_transparent_pixels_stay_transparent(self):
        moved = Aligner().apply_transform(red_on_transparent(), np.float32([[1, 0, 0.5], [0, 1, 0]]), (100, 50))
        self.assertTrue((moved[:, 55:] == 0).all())

    def test_opaque_images_are_the_same_as_before_inside(self):
        image = opaque_noise(120, 160)
        matrix = cv2.getRotationMatrix2D((80, 60), 3.0, 1.05)
        matrix[:, 2] += (2.3, -1.7)
        moved, valid = Aligner().apply_transform_with_mask(image, matrix)
        before = cv2.warpAffine(image, matrix, (160, 120), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        inside = valid == 255
        self.assertTrue(inside.any())
        self.assertTrue(np.array_equal(moved[inside], before[inside]))  # 不透明な所は、1 段も変わらない
        self.assertTrue((moved[inside][:, 3] == 255).all())

    def test_bgr_images_are_moved_as_before(self):
        image = opaque_noise(60, 80, channels=3)
        matrix = np.float32([[1, 0, 1.25], [0, 1, -0.5]])
        before = cv2.warpAffine(image, matrix, (80, 60), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        self.assertTrue(np.array_equal(Aligner().apply_transform(image, matrix), before))

    def test_pieces_that_did_not_move_are_copied_exactly(self):
        # ずれていないピースは、整数 px の移動（ふつうは、計算の誤差のある単位行列）になる。どの画素も
        # 元の 1 画素の写しなので、アルファを掛けずに、前と同じくそのまま写す（掛けて戻すと 8bit の丸めで、
        # ほとんど透明な画素の色が変わる）
        image = np.random.default_rng(3).integers(0, 256, (90, 120, 4), dtype=np.uint8)  # 半透明だらけ
        matrices = {
            "単位行列": np.eye(2, 3),
            "誤差のある単位行列（見本で出た物）": np.array([[1.0, -5.7e-18, 9.8e-16], [5.7e-18, 1.0, -2.4e-14]]),
            "float32 の単位行列": np.eye(2, 3, dtype=np.float32),
            "整数 px の移動": np.float64([[1, 0, 3], [0, 1, -2]]),
        }
        for name, matrix in matrices.items():
            with self.subTest(matrix=name):
                moved, valid = Aligner().apply_transform_with_mask(image, matrix)
                before = cv2.warpAffine(image, matrix, (120, 90), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
                self.assertTrue(np.array_equal(moved, before), "動かしていない画素の色が変わった")
                valid_before = cv2.warpAffine(np.full((90, 120), 255, np.uint8), matrix, (120, 90),
                                              flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                self.assertTrue(np.array_equal(valid, valid_before))

    def test_moves_below_a_pixel_are_still_interpolated_with_alpha(self):
        from aligner import _moves_whole_pixels

        size = (4000, 3000)
        self.assertTrue(_moves_whole_pixels(np.float64([[1, 0, -7], [0, 1, 12]]), size))
        self.assertFalse(_moves_whole_pixels(np.float64([[1, 0, 0.01], [0, 1, 0]]), size))
        self.assertFalse(_moves_whole_pixels(np.float64([[1, 0, 0], [0, 1, 0.5]]), size))
        # 0.001° の回転でも、大きな画像の隅では 1/1000 px を超えて動く
        self.assertFalse(_moves_whole_pixels(cv2.getRotationMatrix2D((2000, 1500), 0.001, 1.0), size))
        self.assertFalse(_moves_whole_pixels(np.float64([[1.0001, 0, 0], [0, 1.0001, 0]]), size))
        self.assertFalse(_moves_whole_pixels(np.full((2, 3), np.nan), size))

    def test_resize_bgra_to_the_same_size_copies(self):
        image = np.random.default_rng(4).integers(0, 256, (30, 40, 4), dtype=np.uint8)
        copied = cv2_utils.resize_bgra(image, (40, 30))
        self.assertTrue(np.array_equal(copied, image))
        self.assertFalse(np.shares_memory(copied, image))

    def test_resize_bgra_keeps_the_edge_red(self):
        small = cv2_utils.resize_bgra(red_on_transparent(50, 101, 51), (34, 17), interpolation=cv2.INTER_AREA)
        row = small[8]
        partial = [pixel for pixel in row if 0 < pixel[3] < 255]
        self.assertTrue(partial, "境目の半透明の画素が無い")
        for pixel in partial:
            self.assertEqual(tuple(int(v) for v in pixel[:3]), RED, pixel)  # 前は (0, 0, 43, 43)

    def test_resize_bgra_leaves_bgr_images_to_cv2(self):
        image = opaque_noise(40, 50, channels=3)
        self.assertTrue(np.array_equal(cv2_utils.resize_bgra(image, (25, 20)),
                                       cv2.resize(image, (25, 20), interpolation=cv2.INTER_AREA)))

    def test_grid_tiler_shrinks_without_dark_edges(self):
        from PySide6.QtWidgets import QApplication

        import grid_tiler

        QApplication.instance() or QApplication([])
        window = grid_tiler.GridTilerWindow()
        self.addCleanup(window.close)
        # 縁のくっきりした赤い円（LINE_AA で描くと、元の画像の縁が先に暗くなるので使わない）
        source = np.zeros((1500, 1500, 4), np.uint8)
        cv2.circle(source, (750, 750), 500, (*RED, 255), -1, lineType=cv2.LINE_8)
        window.source_image = source
        window.combo_grid.setCurrentIndex(0)  # 2x2 → 3000px なので、縮めてから並べる
        tiled = window._create_tiled_image()
        self.assertEqual(tiled.shape[:2], (2400, 2400))
        partial = tiled[(tiled[:, :, 3] > 0) & (tiled[:, :, 3] < 255)]
        self.assertGreater(len(partial), 100)
        self.assertGreaterEqual(int(partial[:, 2].min()), 250, "縮めた輪郭の赤が、黒と混ざって暗くなった")


class TrimRectTest(unittest.TestCase):

    def full(self, height=400, width=600):
        return np.full((height, width), 255, np.uint8)

    def moved(self, matrix, image=None):
        if image is None:
            image = opaque_noise(400, 600)
        return Aligner().apply_transform_with_mask(image, matrix, (image.shape[1], image.shape[0]))

    def test_rotation_leaves_no_blank_corners(self):
        for degrees in (0.5, 2.0, -5.0):
            with self.subTest(degrees=degrees):
                image = opaque_noise(400, 600)
                moved, valid = self.moved(cv2.getRotationMatrix2D((300, 200), degrees, 1.0), image)
                rect = cv2_utils.compute_common_valid_rect([self.full(), valid], margin=0)
                x, y, w, h = rect
                self.assertTrue((valid[y:y + h, x:x + w] == 255).all(), "矩形の中に空白が残った")
                cropped = cv2_utils.crop_image(moved, rect)
                self.assertTrue((cropped[:, :, 3] == 255).all())
                # 切りすぎていない（傾きの分だけ小さくなる）
                slack = np.tan(np.radians(abs(degrees)))
                self.assertGreater(w, 600 - 2 * 400 * slack - 4)
                self.assertGreater(h, 400 - 2 * 600 * slack - 4)

    def test_sub_pixel_moves_leave_no_half_transparent_edge(self):
        for shift in ((0.3, 0.0), (0.45, 0.45), (-0.3, 0.0), (3.4, -2.4), (0.02, 0.0)):
            with self.subTest(shift=shift):
                moved, valid = self.moved(np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]))
                rect = cv2_utils.compute_common_valid_rect([self.full(), valid], margin=0)
                cropped = cv2_utils.crop_image(moved, rect)
                self.assertTrue((cropped[:, :, 3] == 255).all(), "縁に半透明の画素が残った")

    def test_sub_pixel_moves_of_bgr_images_leave_no_dark_edge(self):
        image = np.full((400, 600, 3), 200, np.uint8)
        moved, valid = self.moved(np.float32([[1, 0, 0.45], [0, 1, 0.0]]), image)
        rect = cv2_utils.compute_common_valid_rect([self.full(), valid], margin=0)
        cropped = cv2_utils.crop_image(moved, rect)
        self.assertGreaterEqual(int(cropped.min()), 199, "縁に、外の黒と混ざった暗い列が残った")  # 前は 110

    def test_identity_and_whole_pixel_moves_keep_the_size(self):
        _, valid = self.moved(np.float32([[1, 0, 0], [0, 1, 0]]))
        self.assertEqual(cv2_utils.compute_common_valid_rect([self.full(), valid]), (0, 0, 600, 400))
        _, valid = self.moved(np.float32([[1, 0, 3], [0, 1, -2]]))
        self.assertEqual(cv2_utils.compute_common_valid_rect([self.full(), valid]), (3, 0, 597, 398))

    def test_rectangular_gaps_give_the_same_rect_as_before(self):
        # 平行移動だけなら、共通部分そのものが矩形（前の外接矩形と同じ）
        left_gap, top_gap = self.full(), self.full()
        left_gap[:, :10] = 0
        top_gap[:6, :] = 0
        self.assertEqual(cv2_utils.compute_common_valid_rect([left_gap, top_gap]), (10, 6, 590, 394))

    def test_margin_grows_the_rect_inside_the_image(self):
        mask = self.full()
        mask[:, :10] = 0
        mask[-5:, :] = 0
        self.assertEqual(cv2_utils.compute_common_valid_rect([mask], margin=3), (7, 0, 593, 398))
        self.assertEqual(cv2_utils.compute_common_valid_rect([mask], margin=100), (0, 0, 600, 400))

    def test_no_common_part_gives_none(self):
        left, right = np.zeros((20, 30), np.uint8), np.zeros((20, 30), np.uint8)
        left[:, :10] = 255
        right[:, 20:] = 255
        self.assertIsNone(cv2_utils.compute_common_valid_rect([left, right]))
        self.assertIsNone(cv2_utils.compute_common_valid_rect([self.full(20, 30), self.full(20, 31)]))
        self.assertIsNone(cv2_utils.compute_common_valid_rect([]))

    def test_rows_with_holes_still_give_a_rect_without_invalid_pixels(self):
        mask = self.full(30, 40)
        mask[10:20, 15] = 0  # 縦に細い穴
        rect = cv2_utils.compute_common_valid_rect([mask])
        x, y, w, h = rect
        self.assertTrue((mask[y:y + h, x:x + w] == 255).all())
        self.assertEqual(w * h, 30 * 24)  # 穴の右側の 24 列 × 全部の行が、いちばん広い

    def test_the_rect_is_the_largest_one(self):
        # 小さな凸の四角形（長方形を写した物）の重なりで、総当たりで求めた最大と比べる
        rng = np.random.default_rng(3)
        for trial in range(40):
            height, width = int(rng.integers(8, 16)), int(rng.integers(8, 16))
            masks = []
            for _ in range(2):
                matrix = cv2.getRotationMatrix2D((width / 2, height / 2), float(rng.uniform(-30, 30)),
                                                 float(rng.uniform(0.8, 1.2)))
                matrix[:, 2] += rng.uniform(-2, 2, 2)
                _, valid = Aligner().apply_transform_with_mask(np.zeros((height, width, 3), np.uint8),
                                                               matrix, (width, height))
                masks.append(valid)
            common = np.minimum(masks[0], masks[1]) > 0
            with self.subTest(trial=trial):
                rect = cv2_utils.compute_common_valid_rect(masks)
                self.assertEqual(0 if rect is None else rect[2] * rect[3], brute_force_largest_area(common))
                if rect is not None:
                    x, y, w, h = rect
                    self.assertTrue(common[y:y + h, x:x + w].all())


def brute_force_largest_area(valid):
    """True だけでできた矩形の、いちばん広い面積（総当たり。小さなマスク用）"""
    height, width = valid.shape
    table = np.zeros((height + 1, width + 1), np.int64)
    table[1:, 1:] = valid.astype(np.int64).cumsum(0).cumsum(1)
    best = 0
    for y1 in range(height):
        for y2 in range(y1 + 1, height + 1):
            for x1 in range(width):
                for x2 in range(x1 + 1, width + 1):
                    area = (y2 - y1) * (x2 - x1)
                    if area > best and table[y2, x2] - table[y1, x2] - table[y2, x1] + table[y1, x1] == area:
                        best = area
    return best


class CompositorRoundingTest(unittest.TestCase):

    def test_the_same_color_stays_the_same(self):
        compositor = Compositor()
        base = np.zeros((1, 256, 4), np.uint8)
        base[:, :] = (100, 150, 200, 255)
        diff = base.copy()
        diff[0, :, 3] = np.arange(256)  # 差分のアルファを 0〜255 の全部で試す
        merged = compositor.composite(base, diff)
        self.assertTrue((merged == base).all(), "同じ色を重ねたのに、色が変わった")  # 前は 34 通りで 1 段暗い

    def test_outside_the_mask_the_base_is_unchanged(self):
        compositor = Compositor()
        base = np.random.default_rng(0).integers(0, 256, (64, 64, 4), dtype=np.uint8)
        base[:, :, 3] = 255
        diff = np.random.default_rng(1).integers(0, 256, (64, 64, 4), dtype=np.uint8)
        mask = np.zeros((64, 64), np.uint8)
        merged = compositor.composite(base, compositor.apply_mask_to_diff(diff, mask, 0))
        self.assertTrue(np.array_equal(merged, base))


if __name__ == "__main__":
    unittest.main()
