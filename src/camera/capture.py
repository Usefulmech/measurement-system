import cv2


def get_camera():

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise Exception("Camera not accessible")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    return cap