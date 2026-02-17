import cv2
from scipy.spatial import distance


def measure_objects(frame, contours, pixel_per_cm):

    for c in contours[1:]:

        if cv2.contourArea(c) < 1000:
            continue

        rect = cv2.minAreaRect(c)
        box = cv2.boxPoints(rect)
        box = box.astype("int")

        cv2.drawContours(frame, [box], -1, (0, 255, 0), 2)

        (tl, tr, br, bl) = box

        width = distance.euclidean(tl, tr) / pixel_per_cm
        height = distance.euclidean(tr, br) / pixel_per_cm

        mid_x = int((tl[0] + br[0]) / 2)
        mid_y = int((tl[1] + br[1]) / 2)

        text = f"{width:.1f}cm x {height:.1f}cm"

        cv2.putText(
            frame,
            text,
            (mid_x - 50, mid_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2
        )

    return frame