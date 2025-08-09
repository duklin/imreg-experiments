from pathlib import Path

import cv2 as cv
import numpy as np
import pyexr
from numpy.typing import NDArray


def linear_to_srgb(img: NDArray) -> NDArray:
    limit = 0.0031308
    with np.errstate(invalid="ignore"):
        return np.where(img > limit, 1.055 * (img ** (1.0 / 2.4)) - 0.055, 12.92 * img)


def exr_to_uint8(img: NDArray) -> NDArray:
    srgb_img = linear_to_srgb(img)
    with np.errstate(invalid="ignore"):
        return (np.clip(srgb_img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def get_images_from_folder(
    dirpath: Path,
) -> tuple[list[Path], list[NDArray], list[NDArray]]:
    file_paths, images, masks = [], [], []

    for fp in sorted(list(dirpath.glob("*.exr"))):
        img = pyexr.read(fp)
        assert img.shape[2] == 3, f"Image {fp} does not have 3 channels"
        img_rgb = exr_to_uint8(img)
        img_bgr = cv.cvtColor(img_rgb, cv.COLOR_RGB2BGR)

        mask_shape = (*img.shape[:2], 1)
        mask = np.ones(shape=mask_shape, dtype=np.uint8) * 255
        mask[np.isnan(img[..., 0])] = 0

        file_paths.append(fp)
        images.append(img_bgr)
        masks.append(mask)

    return file_paths, images, masks


def main(args):
    file_paths, images, masks = get_images_from_folder(args.dirpath)

    idx = 0
    cv.imshow(f"{file_paths[idx]}", images[idx])
    cv.imshow("mask", masks[idx])
    cv.waitKey()


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--dirpath", required=True, type=Path)
    args = parser.parse_args()

    main(args)
