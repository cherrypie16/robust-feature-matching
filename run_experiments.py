import json

import pandas as pd

from src.adaptive import run_adaptive
from src.dataset import TABLES_DIR, image_pairs, split_sequences
from src.matching import run_method
from src.metrics import evaluate


def summarize(rows):
    groups = rows.groupby(["category", "experiment"], sort=False)
    summary = groups.agg(
        pairs=("success", "size"),
        failures=("failed", "sum"),
        keypoints_reference=("keypoints_reference", "mean"),
        keypoints_target=("keypoints_target", "mean"),
        matches=("matches", "mean"),
        inliers=("inliers", "mean"),
        precision=("precision", "mean"),
        inlier_ratio=("inlier_ratio", "mean"),
        corner_error=("corner_error", "mean"),
        success_rate=("success", "mean"),
        extraction_ms=("extraction_ms", "median"),
        matching_ms=("matching_ms", "median"),
        ransac_ms=("ransac_ms", "median"),
        total_ms=("total_ms", "median"),
        mean_total_ms=("total_ms", "mean"),
    )
    fallback = rows["experiment"].eq("adaptive") & rows["selected_method"].eq("sift")
    summary["fallback_rate"] = fallback.groupby(
        [rows["category"], rows["experiment"]], sort=False
    ).mean()
    summary.loc[summary.index.get_level_values("experiment") != "adaptive", "fallback_rate"] = None
    return summary.reset_index()


def main():
    thresholds = json.loads((TABLES_DIR / "thresholds.json").read_text())
    _, test = split_sequences()

    rows = []
    for sequence, index, reference, target, ground_truth in image_pairs(test):
        results = {
            method: run_method(reference, target, method)
            for method in ("sift", "orb", "akaze")
        }
        results["adaptive"] = run_adaptive(reference, target, **thresholds)

        for experiment, result in results.items():
            rows.append({
                "sequence": sequence,
                "pair": index,
                "category": "illumination" if sequence.startswith("i_") else "viewpoint",
                "experiment": experiment,
                **evaluate(result, ground_truth, reference.shape),
            })

    rows = pd.DataFrame(rows)
    rows.to_csv(TABLES_DIR / "test_pairs.csv", index=False)
    summary = pd.concat([summarize(rows), summarize(rows.assign(category="overall"))])
    summary.to_csv(TABLES_DIR / "summary.csv", index=False)


if __name__ == "__main__":
    main()
