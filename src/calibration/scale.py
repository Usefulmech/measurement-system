import cv2
import numpy as np
from scipy.spatial import distance


REFERENCE_WIDTH = 21.0  # cm (A4 paper short side)


def _order_box_points(pts: np.ndarray) -> np.ndarray:
    """Return box points in order: top-left, top-right, bottom-right, bottom-left.

    Uses the standard sum/diff trick and returns float32 points.
    """
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def get_scale(contours, reference_width: float = REFERENCE_WIDTH, area_threshold: float = 1000.0,
              ar_tolerance: float = 0.25) -> float:
    """Estimate pixels-per-cm using a detected reference rectangle.

    Algorithm improvements over the simple approach:
    - Ignores tiny contours using `area_threshold`.
    - Prefers contours whose aspect ratio matches A4 (29.7/21.0) within
      a relative tolerance `ar_tolerance`.
    - Computes both top/bottom and left/right edge lengths and uses the
      averaged shorter side as the reference (more robust to perspective/noise).

    Returns pixels per centimeter (float) or None on failure.
    """
    if not contours:
        return None

    # collect candidate contours with valid minAreaRect sizes
    candidates = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < area_threshold:
            continue
        rect = cv2.minAreaRect(c)
        (w, h) = rect[1]
        if w <= 0 or h <= 0:
            continue
        ar = max(w, h) / min(w, h)
        candidates.append((c, area, rect, ar))

    expected_ar = 29.7 / 21.0

    # Prefer candidate with aspect ratio close to expected (within tolerance)
    best = None
    best_score = float("inf")
    for c, area, rect, ar in candidates:
        score = abs(ar - expected_ar)
        if score < best_score and score <= ar_tolerance * expected_ar:
            best = (c, rect)
            best_score = score

    # Fallbacks: choose largest candidate by area, else revert to first contour
    if best is None:
        if candidates:
            candidates.sort(key=lambda x: x[1], reverse=True)
            best = (candidates[0][0], candidates[0][2])
        else:
            # revert to original simple behavior
            ref = contours[0]
            rect = cv2.minAreaRect(ref)
            if rect[1][0] == 0 or rect[1][1] == 0:
                return None
            box = cv2.boxPoints(rect).astype("float32")
            pts = _order_box_points(box)
            widthA = distance.euclidean(pts[0], pts[1])
            widthB = distance.euclidean(pts[2], pts[3])
            width_pixels = (widthA + widthB) / 2.0
            if width_pixels == 0:
                return None
            return width_pixels / reference_width

    # Use the selected rect to measure averaged edge lengths
    rect = best[1]
    box = cv2.boxPoints(rect).astype("float32")
    pts = _order_box_points(box)

    top = distance.euclidean(pts[0], pts[1])
    bottom = distance.euclidean(pts[2], pts[3])
    left = distance.euclidean(pts[0], pts[3])
    right = distance.euclidean(pts[1], pts[2])

    width_pixels = (top + bottom) / 2.0
    height_pixels = (left + right) / 2.0

    # The reference short side for A4 is the smaller of the two measured sides
    ref_pixels = width_pixels if width_pixels <= height_pixels else height_pixels

    if ref_pixels == 0:
        return None

    pixel_per_cm = ref_pixels / reference_width
    return float(pixel_per_cm)