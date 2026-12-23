from src.matching import run_method


def is_reliable(result, min_inliers, min_ratio):
    return (
        result.homography is not None
        and result.inlier_count >= min_inliers
        and result.inlier_ratio >= min_ratio
    )


def run_adaptive(image1, image2, min_inliers, min_ratio):
    orb = run_method(image1, image2, "orb")
    if is_reliable(orb, min_inliers, min_ratio):
        return orb

    sift = run_method(image1, image2, "sift")
    for stage, time in orb.times.items():
        sift.times[stage] += time
    return sift
