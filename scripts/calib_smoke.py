"""Sanity script: print expected calibration shapes / sizes."""
from pathlib import Path

import numpy as np

from src.export.calibration_data import gen_imagenet_like, gen_tabular


def main():
    out = Path("artifacts/_smoke")
    gen_imagenet_like(2, 4, 224, out / "img")
    gen_tabular(2, 4, 30, out / "tab")
    img = np.load(sorted((out / "img").glob("*.npy"))[0])
    tab = np.load(sorted((out / "tab").glob("*.npy"))[0])
    print("img:", img.shape, img.dtype)
    print("tab:", tab.shape, tab.dtype)


if __name__ == "__main__":
    main()
