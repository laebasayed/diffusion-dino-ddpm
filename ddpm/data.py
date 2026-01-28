"""Loading the dino dataset."""

import os

import numpy as np
import pandas as pd


HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(HERE, "data", "Datashape.tsv")


def load_dino(path=DEFAULT_PATH):
    """
    Return the dino points as (raw, normalized) numpy arrays.

    The file holds 13 shapes of 142 points each; only `dino` is used here. Points are
    scaled to [-1, 1] with one shared scale factor for both axes, so the aspect ratio
    is preserved -- normalising x and y independently would shear the shape.
    """
    frame = pd.read_csv(path, sep="\t")
    raw = frame.loc[frame["dataset"] == "dino", ["x", "y"]].to_numpy(dtype=np.float32)
    if len(raw) == 0:
        raise ValueError(f"no 'dino' rows found in {path}")

    lo, hi = raw.min(), raw.max()
    normalized = 2.0 * (raw - lo) / (hi - lo) - 1.0
    return raw, normalized


def denormalize(points, raw):
    """Map [-1, 1] back to the original units of `raw`."""
    lo, hi = raw.min(), raw.max()
    return (points + 1.0) / 2.0 * (hi - lo) + lo
