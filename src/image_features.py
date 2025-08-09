import cv2 as cv
import numpy as np
from numpy.typing import NDArray

from src.image_registration import FeatureBasedImageRegistration


def show_features(img: NDArray, features: cv.detail.ImageFeatures):
    img_keypoints = np.empty((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    cv.drawKeypoints(img, features.keypoints, img_keypoints)
    cv.imshow("features", img_keypoints)
    cv.waitKey()


def main(args):
    from src.rotated_measurements import get_images_from_folder

    _, input_images, masks = get_images_from_folder(args.dirpath)

    idx = 0
    imreg = FeatureBasedImageRegistration()
    features = imreg.get_features(input_images[idx], masks[idx])
    print(f"Number of keypoints: {len(features.keypoints)}")
    show_features(input_images[idx], features)


if __name__ == "__main__":
    from argparse import ArgumentParser
    from pathlib import Path

    parser = ArgumentParser()
    parser.add_argument("--dirpath", required=True, type=Path)
    args = parser.parse_args()

    main(args)
