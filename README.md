# Image Registration Experiments

The purpose of this repository is to showcase the different approaches for the task of Image Registration / Image Alignment.

This repository is heavily dependent on OpenCV. Currently, it has 3 approaches for solving the Image Registration problem:

### Feature Based
- https://docs.opencv.org/4.x/d8/d19/tutorial_stitcher.html#autotoc_md1177
- https://docs.opencv.org/4.x/d1/d46/group__stitching.html
- https://raw.githubusercontent.com/opencv/opencv/4.x/samples/cpp/stitching_detailed.cpp
- https://raw.githubusercontent.com/opencv/opencv/4.x/samples/python/stitching_detailed.py

### Pixel Based (Enhanced Correlation Coefficient)
- https://docs.opencv.org/4.x/dc/d6b/group__video__track.html#ga1aa357007eaec11e9ed03500ecbcbe47
- https://inria.hal.science/file/index/docid/864385/filename/PAMI_2008_preprint.pdf

### Pixel Based (From opencv contrib packages based on Richard Szeliski's book)
- https://docs.opencv.org/4.x/db/d61/group__reg.html
- https://pages.cs.wisc.edu/~dyer/cs534/papers/szeliski-alignment-tutorial.pdf

## Installation
```sh
python -m venv .venv
.\.venv\Scripts\Activate.ps1  # Windows
source ./venv/bin/activate  # Linux, MacOS
pip install opencv-python pyexr 
pip install opencv-contrib-python largestinteriorrectangle  # optional, only needed for PixelBasedSzeliski approach
```

## Usage
The following command will run Image Registration using one of the approaches on multiple directories.
```sh
python -m src --approach (feature|pixel_ecc|pixel_szeliski) --dirpath <path-to-input-exr-images> <another-path-to-input-exr-images> ...
```
The aligned images are going to be saved in the same directory with a prefix that corresponds to the chosen approach.
Example:

`python -m src --approach feature --dirpath input_data/LTH-Beige input_data/TRP-BastMatRed`

#### Debugging commands:
- Validate that images are correctly loaded:
```sh
python -m src.rotated_measurements --dirpath input_data/
```
- Validate that image features are detected:
```sh
python -m src.image_features --dirpath input_data/
```

## ToDos
- In the feature based approach experiment with different feature detectors (ORB, Sift, Surf, ...) and different parameters (number of features, scales, contrast threshold, ...)
- Try a combination of both approaches: coarse alignment with the feature-based approach, then fine alignment with the pixel-based approach
- Add a debug option to output some intermediate images (ex. found matches from the Feature Matcher in FeatureBased approach, (template, img) pair images in pixel-based approach, ...)
- Add logging and use tqdm for progress bar