import cv2
import numpy as np

PIXEL_THRESHOLD = 3.0


def project(points, homography):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, homography).reshape(-1, 2)


def matching_precision(result, ground_truth):
    if not result.matches:
        return 0.0
    errors = np.linalg.norm(project(result.points1, ground_truth) - result.points2, axis=1)
    return float(np.mean(errors < PIXEL_THRESHOLD))


def corner_error(homography, ground_truth, shape):
    if homography is None:
        return np.nan
    height, width = shape
    corners = [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)]
    difference = project(corners, homography) - project(corners, ground_truth)
    return float(np.linalg.norm(difference, axis=1).mean())


def evaluate(result, ground_truth, shape):
    error = corner_error(result.homography, ground_truth, shape)
    return {
        "selected_method": result.method,
        "keypoints_reference": len(result.keypoints1),
        "keypoints_target": len(result.keypoints2),
        "matches": len(result.matches),
        "inliers": result.inlier_count,
        "precision": matching_precision(result, ground_truth),
        "inlier_ratio": result.inlier_ratio,
        "failed": result.homography is None,
        "corner_error": error,
        "success": bool(error <= PIXEL_THRESHOLD),
        **result.times,
    }
