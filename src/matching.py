from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from src.features import NORMS, extract

RATIO_THRESHOLD = 0.75
RANSAC_THRESHOLD = 3.0


@dataclass
class Result:
    method: str
    keypoints1: list
    keypoints2: list
    matches: list
    homography: np.ndarray | None
    inliers: np.ndarray
    times: dict

    @property
    def points1(self):
        return np.float32([self.keypoints1[m.queryIdx].pt for m in self.matches]).reshape(-1, 2)

    @property
    def points2(self):
        return np.float32([self.keypoints2[m.trainIdx].pt for m in self.matches]).reshape(-1, 2)

    @property
    def inlier_count(self):
        return int(self.inliers.sum())

    @property
    def inlier_ratio(self):
        return self.inlier_count / len(self.matches) if self.matches else 0.0


def match(descriptors1, descriptors2, norm):
    if descriptors1 is None or descriptors2 is None or len(descriptors2) < 2:
        return []
    neighbours = cv2.BFMatcher(norm).knnMatch(descriptors1, descriptors2, k=2)
    return [
        pair[0]
        for pair in neighbours
        if len(pair) == 2 and pair[0].distance < RATIO_THRESHOLD * pair[1].distance
    ]


def estimate_homography(points1, points2):
    no_inliers = np.zeros(len(points1), dtype=bool)
    if len(points1) < 4:
        return None, no_inliers
    homography, mask = cv2.findHomography(points1, points2, cv2.RANSAC, RANSAC_THRESHOLD)
    if homography is None or not np.isfinite(homography).all():
        return None, no_inliers
    return homography, mask.ravel().astype(bool)


def run_method(image1, image2, method):
    start = perf_counter()
    keypoints1, descriptors1 = extract(image1, method)
    keypoints2, descriptors2 = extract(image2, method)
    extracted = perf_counter()

    matches = match(descriptors1, descriptors2, NORMS[method])
    matched = perf_counter()

    result = Result(method, keypoints1, keypoints2, matches, None, None, {})
    result.homography, result.inliers = estimate_homography(result.points1, result.points2)
    end = perf_counter()

    result.times = {
        "extraction_ms": (extracted - start) * 1000,
        "matching_ms": (matched - extracted) * 1000,
        "ransac_ms": (end - matched) * 1000,
        "total_ms": (end - start) * 1000,
    }
    return result
