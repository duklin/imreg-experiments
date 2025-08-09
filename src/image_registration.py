import cv2 as cv

import numpy as np
from numpy.typing import NDArray


class ImageRegistration:
    def __init__(self):
        pass

    def run(
        self, images: list[NDArray], masks: list[NDArray]
    ) -> tuple[list[int], list[NDArray]]:
        pass


class FeatureBasedImageRegistration(ImageRegistration):
    def __init__(self):
        super().__init__()
        self.feature_finder = cv.SIFT.create(contrastThreshold=0.01)
        self.matcher = cv.detail.AffineBestOf2NearestMatcher(
            full_affine=False, try_use_gpu=False, match_conf=0.45
        )
        self.estimator = cv.detail.AffineBasedEstimator()

    def get_features(self, img: NDArray, mask: NDArray) -> cv.detail.ImageFeatures:
        """Erode the mask to detect features only from the relevant part of the image"""
        erosion_size = 5
        element = cv.getStructuringElement(
            cv.MORPH_RECT,
            (2 * erosion_size + 1, 2 * erosion_size + 1),
            (erosion_size, erosion_size),
        )
        mask_eroded = cv.erode(mask, element)
        img_gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        features = cv.detail.computeImageFeatures2(
            self.feature_finder, img_gray, mask_eroded
        )
        return features

    def run(
        self, images: list[NDArray], masks: list[NDArray]
    ) -> tuple[list[int], list[NDArray]]:
        features = [self.get_features(img, mask) for img, mask in zip(images, masks)]

        matches = self.matcher.apply2(features)
        self.matcher.collectGarbage()

        indices = cv.detail.leaveBiggestComponent(
            features, matches, conf_threshold=0.75
        )
        if len(indices) < 2:
            print("Need more images")
            exit()

        ok, cameras = self.estimator.apply(features, matches, None)

        if ok:
            aligned_images = []
            for idx in indices:
                rows, cols, _ = images[idx].shape
                warped = cv.warpAffine(
                    images[idx],
                    cameras[idx].R[:2, :],
                    (cols, rows),
                    flags=cv.INTER_LINEAR + cv.WARP_INVERSE_MAP,
                )
                aligned_images.append(warped)

            return indices.tolist(), aligned_images

        raise Exception("Estimator failed")


class PixelBasedECC(ImageRegistration):
    def __init__(self):
        self.warp_type = cv.MOTION_EUCLIDEAN
        self.term_criteria = (cv.TermCriteria_COUNT, 200, 0.0001)

    def run(
        self, images: list[NDArray], masks: list[NDArray]
    ) -> tuple[list[int], list[NDArray]]:
        template_idx = len(images) // 2
        template_mask = masks[template_idx]
        template_img_gray = cv.cvtColor(images[template_idx], cv.COLOR_BGR2GRAY)

        aligned_idxs, aligned_imgs = [], []
        for idx, (img, mask) in enumerate(zip(images, masks)):
            img_gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
            interesection = template_mask & mask
            erosion_size = 5
            element = cv.getStructuringElement(
                cv.MORPH_RECT,
                (2 * erosion_size + 1, 2 * erosion_size + 1),
                (erosion_size, erosion_size),
            )
            interesection = cv.erode(interesection, element)
            eye2x3 = np.eye(2, 3, dtype=np.float32)
            try:
                cc, warp_matrix = cv.findTransformECC(
                    template_img_gray,
                    img_gray,
                    eye2x3,
                    self.warp_type,
                    self.term_criteria,
                    inputMask=interesection,
                )
                print(f"{idx}: correlation coefficient: {cc}")
                if cc > 0.25:
                    aligned_img = cv.warpAffine(
                        img,
                        warp_matrix,
                        (img.shape[1], img.shape[0]),
                        None,
                        cv.INTER_LINEAR + cv.WARP_INVERSE_MAP,
                    )
                    aligned_idxs.append(idx)
                    aligned_imgs.append(aligned_img)
            except cv.error as e:
                print(f"{idx}: {e.msg}")

        return aligned_idxs, aligned_imgs


class PixelBasedSzeliski(ImageRegistration):
    def __init__(self):
        super().__init__()
        self.euclid_mapper = cv.reg.MapperGradEuclid()
        self.mapper = cv.reg.MapperPyramid(self.euclid_mapper)

    def run(
        self, images: list[NDArray], masks: list[NDArray]
    ) -> tuple[list[NDArray], list[NDArray]]:
        """
        NOTE: This approach does not have a way to validate how good the alignment is.
        That is why all the images are returned as aligned, even when the alignment is not successful.
        """
        import largestinteriorrectangle as lir
        
        template_idx = len(images) // 2
        template_mask = masks[template_idx]
        template_img_gray = cv.cvtColor(images[template_idx], cv.COLOR_BGR2GRAY)

        aligned_idxs, aligned_imgs = [], []
        for idx, (img, mask) in enumerate(zip(images, masks)):
            img_gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

            interesection = (template_mask & mask).astype(bool).squeeze()
            x, y, w, h = lir.lir(interesection)

            cropped_template = template_img_gray[y : y + h, x : x + w]
            cropped_img = img_gray[y : y + h, x : x + w]

            cropped_template = cropped_template.astype(np.float32)
            cropped_img = cropped_img.astype(np.float32)

            euclid_map = self.mapper.calculate(cropped_template, cropped_img)
            aligned_img = euclid_map.inverseWarp(img)

            aligned_idxs.append(idx)
            aligned_imgs.append(aligned_img)

        return aligned_idxs, aligned_imgs
