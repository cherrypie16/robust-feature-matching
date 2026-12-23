# Robust Feature Description and Matching Under Illumination and Viewpoint Changes

Comparative evaluation of SIFT, ORB and AKAZE on HPatches, together with a confidence-based adaptive ORB → SIFT fallback.

## Method

All methods use grayscale images, at most 1,000 keypoints per image, KNN matching with a 0.75 ratio test and RANSAC homography estimation (3 px threshold).

The adaptive method runs ORB first and keeps its result if the homography is estimated and both the inlier count and inlier ratio reach their thresholds. Otherwise, it runs SIFT.

## Dataset

Download the full image sequences (`hpatches-sequences-release`) from [HPatches](https://hpatches.github.io/) and extract them to:

```text
data/hpatches-sequences-release/
```

The sequences are split into 30% validation and 70% test, stratified by illumination and viewpoint.

## Setup

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
```

## Usage

Run from the repository root, in this order:

```bash
python tune_thresholds.py    # select thresholds on the validation set
python run_experiments.py    # evaluate all methods on the test set
python -m src.visualize      # generate plots and match visualizations
```

Tables are saved to `results/tables/` and figures to `results/figures/`.

## Metrics

- Matching precision (3 px)
- Inlier ratio
- Mean corner error and homography success rate (3 px)
- Execution time and fallback rate

## Structure

```text
├── paper/                 # article source
├── src/
│   ├── dataset.py         # data loading and split
│   ├── features.py        # SIFT, ORB, AKAZE
│   ├── matching.py        # ratio test and RANSAC
│   ├── adaptive.py        # ORB → SIFT fallback
│   ├── metrics.py         # evaluation metrics
│   └── visualize.py       # plots and match images
├── tune_thresholds.py
└── run_experiments.py
```

## License

[MIT](LICENSE)