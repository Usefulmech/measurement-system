import cv2


def get_camera(source=1):  # change if needed

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise Exception("DroidCam not accessible")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    return cap