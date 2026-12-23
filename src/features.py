import cv2
import numpy as np

MAX_KEYPOINTS = 1000

DETECTORS = {
    "sift": cv2.SIFT_create(nfeatures=MAX_KEYPOINTS),
    "orb": cv2.ORB_create(nfeatures=MAX_KEYPOINTS),
    "akaze": cv2.AKAZE_create(),
}

NORMS = {
    "sift": cv2.NORM_L2,
    "orb": cv2.NORM_HAMMING,
    "akaze": cv2.NORM_HAMMING,
}


def extract(image, method):
    keypoints, descriptors = DETECTORS[method].detectAndCompute(image, None)
    if len(keypoints) > MAX_KEYPOINTS:
        order = np.argsort([-k.response for k in keypoints])[:MAX_KEYPOINTS]
        keypoints = [keypoints[i] for i in order]
        descriptors = descriptors[order]
    return keypoints, descriptors
