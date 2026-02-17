import cv2

from camera.capture import get_camera
from preprocessing.filters import preprocess
from detection.contours import find_contours
from calibration.scale import get_scale
from measurement.measure import measure_objects
from utility.helpers import draw_results


def main():

    cap = get_camera()

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        processed = preprocess(frame)

        contours = find_contours(processed)

        scale = get_scale(contours)

        if scale is not None:
            frame = measure_objects(frame, contours, scale)

        cv2.imshow("CV Measurement System", frame)

        if cv2.waitKey(1) == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()