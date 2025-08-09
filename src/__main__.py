from argparse import ArgumentParser
from pathlib import Path

import cv2 as cv

import src.image_registration as ir
from src.rotated_measurements import get_images_from_folder


def main(args):
    approaches = {
        "feature": ir.FeatureBasedImageRegistration,
        "pixel_ecc": ir.PixelBasedECC,
        "pixel_szeliski": ir.PixelBasedSzeliski,
    }
    imreg: ir.ImageRegistration = approaches[args.approach]()

    for dirpath in args.dirpath:
        file_paths, images, masks = get_images_from_folder(dirpath)

        aligned_idxs, aligned_images = imreg.run(images, masks)

        for idx, image in zip(aligned_idxs, aligned_images):
            fp = dirpath / f"{args.approach}_{file_paths[idx].stem}.png"
            cv.imwrite(fp, image)

        print(f"{dirpath}: {len(aligned_images)}/{len(images)} are aligned")


if __name__ == "__main__":
    parser = ArgumentParser()

    parser.add_argument(
        "--approach", choices=["feature", "pixel_ecc", "pixel_szeliski"], required=True
    )
    parser.add_argument("--dirpath", type=Path, required=True, nargs="+")

    args = parser.parse_args()

    main(args)
