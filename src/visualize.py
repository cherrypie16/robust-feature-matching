import json

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.adaptive import run_adaptive
from src.dataset import DATA_DIR, FIGURES_DIR, TABLES_DIR, load_pair

matplotlib.use("Agg")

EXPERIMENTS = ["sift", "orb", "akaze", "adaptive"]
LABELS = ["SIFT", "ORB", "AKAZE", "Adaptive"]


def save(figure, name):
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / f"{name}.png", dpi=300)
    plt.close(figure)


def bar_chart(values, ylabel, name):
    figure, axis = plt.subplots()
    axis.bar(LABELS, values.loc[EXPERIMENTS])
    axis.set_ylabel(ylabel)
    save(figure, name)


def plot_summary(summary):
    overall = summary[summary["category"] == "overall"].set_index("experiment")
    bar_chart(overall["precision"], "Matching precision", "precision")
    bar_chart(overall["inlier_ratio"], "Inlier ratio", "inlier_ratio")
    bar_chart(overall["success_rate"], "Homography success rate (3 px)", "homography_accuracy")
    bar_chart(overall["mean_total_ms"], "Mean time per pair (ms)", "computational_cost")

    categories = summary[summary["category"] != "overall"].pivot(
        index="experiment", columns="category", values="success_rate"
    ).loc[EXPERIMENTS]
    categories.index = LABELS
    axis = categories.plot.bar(rot=0)
    axis.set_xlabel("")
    axis.set_ylabel("Homography success rate (3 px)")
    axis.set_ylim(0, 1)
    axis.legend()
    save(axis.figure, "illumination_vs_viewpoint")

    figure, axis = plt.subplots()
    for experiment, label in zip(EXPERIMENTS, LABELS):
        row = overall.loc[experiment]
        axis.scatter(row["mean_total_ms"], row["success_rate"])
        axis.annotate(label, (row["mean_total_ms"], row["success_rate"]))
    axis.set_xlabel("Mean time per pair (ms)")
    axis.set_ylabel("Homography success rate (3 px)")
    axis.margins(0.2)
    save(figure, "accuracy_vs_cost")


def select_examples(pairs):
    adaptive = pairs[pairs["experiment"] == "adaptive"]
    examples = {}
    for category in ("illumination", "viewpoint"):
        successes = adaptive[(adaptive["category"] == category) & adaptive["success"]]
        if not successes.empty:
            ordered = successes.sort_values("corner_error")
            examples[category] = ordered.iloc[len(ordered) // 2]
    failures = adaptive[~adaptive["success"]]
    if not failures.empty:
        examples["failure"] = failures.sort_values("inliers").iloc[0]
    return examples


def draw_matches(reference, target, result):
    canvas = cv2.drawMatches(
        reference, result.keypoints1, target, result.keypoints2, result.matches, None,
        matchColor=(0, 0, 255),
        matchesMask=np.uint8(~result.inliers).tolist(),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    return cv2.drawMatches(
        reference, result.keypoints1, target, result.keypoints2, result.matches, canvas,
        matchColor=(0, 255, 0),
        matchesMask=np.uint8(result.inliers).tolist(),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS | cv2.DrawMatchesFlags_DRAW_OVER_OUTIMG,
    )


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_summary(pd.read_csv(TABLES_DIR / "summary.csv"))

    thresholds = json.loads((TABLES_DIR / "thresholds.json").read_text())
    examples = select_examples(pd.read_csv(TABLES_DIR / "test_pairs.csv"))
    for name, row in examples.items():
        reference, target, _ = load_pair(DATA_DIR / row["sequence"], row["pair"])
        result = run_adaptive(reference, target, **thresholds)
        image = draw_matches(reference, target, result)
        cv2.imwrite(str(FIGURES_DIR / f"matches_{name}.png"), image)


if __name__ == "__main__":
    main()