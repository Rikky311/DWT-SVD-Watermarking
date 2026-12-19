
import cv2
import numpy as np
from math import log10

original = cv2.imread(
    "image/cover/cover.png.png",
    cv2.IMREAD_GRAYSCALE
)

watermarked = cv2.imread(
    "results/watermarked_image.png",
    cv2.IMREAD_GRAYSCALE
)

if original is None or watermarked is None:
    raise FileNotFoundError("Could not load one of the images.")

# Mean Squared Error
mse = np.mean(
    (original.astype(np.float64) -
     watermarked.astype(np.float64)) ** 2
)

# Peak Signal-to-Noise Ratio
if mse == 0:
    psnr = float("inf")
else:
    psnr = 10 * log10((255 ** 2) / mse)

print("Original image dimensions:", original.shape)
print("Watermarked image dimensions:", watermarked.shape)
print("MSE:", mse)
print("PSNR:", psnr, "dB")
