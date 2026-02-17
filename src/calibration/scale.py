import cv2
from scipy.spatial import distance


REFERENCE_WIDTH = 21.0  # cm (A4 paper width)


def get_scale(contours):

    if len(contours) == 0:
        return None

    ref = contours[0]

    rect = cv2.minAreaRect(ref)
    box = cv2.boxPoints(rect)
    box = box.astype("int")

    (tl, tr, br, bl) = box

    width_pixels = distance.euclidean(tl, tr)

    if width_pixels == 0:
        return None

    pixel_per_cm = width_pixels / REFERENCE_WIDTH

    return pixel_per_cm