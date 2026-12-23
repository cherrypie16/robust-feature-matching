import json
from itertools import product

import pandas as pd

from src.adaptive import is_reliable
from src.dataset import TABLES_DIR, image_pairs, split_sequences
from src.matching import run_method
from src.metrics import evaluate

MIN_INLIERS = [10, 20, 30, 40, 50, 75, 100, 150, 200, 250, 300, 400, 500]
MIN_RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
TOLERANCE = 0.02


def main():
    validation, _ = split_sequences()
    pairs = []
    for _, _, reference, target, ground_truth in image_pairs(validation):
        orb = run_method(reference, target, "orb")
        sift = run_method(reference, target, "sift")
        orb_success = evaluate(orb, ground_truth, reference.shape)["success"]
        sift_success = evaluate(sift, ground_truth, reference.shape)["success"]
        pairs.append((orb, orb_success, sift_success))

    rows = []
    for min_inliers, min_ratio in product(MIN_INLIERS, MIN_RATIOS):
        successes, fallbacks = 0, 0
        for orb, orb_success, sift_success in pairs:
            reliable = is_reliable(orb, min_inliers, min_ratio)
            successes += orb_success if reliable else sift_success
            fallbacks += not reliable
        rows.append({
            "min_inliers": min_inliers,
            "min_ratio": min_ratio,
            "success_rate": successes / len(pairs),
            "fallback_rate": fallbacks / len(pairs),
        })

    grid = pd.DataFrame(rows)
    close = grid[grid["success_rate"] >= grid["success_rate"].max() - TOLERANCE]
    best = close.sort_values(
        ["fallback_rate", "success_rate"], ascending=[True, False]
    ).iloc[0]
    thresholds = {
        "min_inliers": int(best["min_inliers"]),
        "min_ratio": float(best["min_ratio"]),
    }

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    grid.to_csv(TABLES_DIR / "validation_grid.csv", index=False)
    (TABLES_DIR / "thresholds.json").write_text(json.dumps(thresholds, indent=2))


if __name__ == "__main__":
    main()