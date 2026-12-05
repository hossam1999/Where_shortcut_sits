"""Synthetic DCA operators copied from their Modules/realistic_dca.py (augment_dca with blur_type='erode' = 'realistic DCA',
augment_binary_dca = 'binary DCA'); _image_alter_selection is a no-op for 224 x 224 inputs. Masks: the released 2022 DCA masks
(github.com/mmu-dermatology-research/dark_corner_artifact_removal Data/DCA_Masks/train/mel, 255 = DCA region), one random mask per
image as in their 'Generate Non-Standardised DCA Dataset' notebook (random.seed(72), mask list in sorted order)."""
import cv2
import numpy as np


def extract_mask_vars(mask):
    mask = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)
    contour_region = np.column_stack(np.where(mask < 1))
    (x, y), radius = cv2.minEnclosingCircle(contour_region.astype(np.float32))
    return (int(x), int(y)), radius


def augment_dca(image, mask, kernel_size=(9, 9), sigma=20, blur_type="dilate", blur_depth=10):
    if blur_type == "erode":
        masked_image = image.copy(); masked_image[mask.astype(bool)] = 0
        blurred_img = cv2.GaussianBlur(src=masked_image, ksize=kernel_size, sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_DEFAULT)
        center, radius = extract_mask_vars(mask); radius = int(radius) - blur_depth
        this_contour = cv2.circle(np.ones(mask.shape), center, radius, (0, 0, 0), -1)
        return np.where(this_contour != np.array([0, 0, 0]), blurred_img, image).astype(np.uint8)
    center, radius = extract_mask_vars(mask); radius = int(radius) + blur_depth
    this_contour = cv2.circle(np.ones(mask.shape), center, radius, (0, 0, 0), -1)
    masked_image = image.copy(); masked_image[this_contour.astype(bool)] = 0
    blurred_img = cv2.GaussianBlur(src=masked_image, ksize=kernel_size, sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_DEFAULT)
    return np.where(mask != np.array([0, 0, 0]), blurred_img, image).astype(np.uint8)


def augment_binary_dca(image, mask):
    out = image.copy(); out[mask.astype(bool)] = 0; return out
