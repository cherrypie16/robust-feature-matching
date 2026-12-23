import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "hpatches-sequences-release"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"

VALIDATION_FRACTION = 0.3
SEED = 42


def split_sequences():
    rng = random.Random(SEED)
    validation, test = [], []
    for prefix in ("i_", "v_"):
        sequences = sorted(DATA_DIR.glob(f"{prefix}*"))
        if not sequences:
            raise FileNotFoundError(f"No {prefix}* sequences in {DATA_DIR}")
        rng.shuffle(sequences)
        size = round(len(sequences) * VALIDATION_FRACTION)
        validation += sequences[:size]
        test += sequences[size:]
    return validation, test


def load_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def load_pair(sequence, index):
    reference = load_image(sequence / "1.ppm")
    target = load_image(sequence / f"{index}.ppm")
    homography = np.loadtxt(sequence / f"H_1_{index}")
    return reference, target, homography


def image_pairs(sequences):
    for sequence in sequences:
        for index in range(2, 7):
            yield sequence.name, index, *load_pair(sequence, index)
