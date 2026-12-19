
import cv2
import numpy as np
import pywt
import matplotlib.pyplot as plt

# 1. Load cover image
image = cv2.imread("Image/cover/cover.png.png")

if image is None:
    raise FileNotFoundError("Cover image not found!")

# 2. Convert to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 3. Convert image to floating-point matrix
gray_image = gray_image.astype(np.float32)

# 4. Apply Haar DWT
LL, (cH, cV, HH) = pywt.dwt2(gray_image, 'haar')

# 5. Print sub-band information
print("Original image shape:", gray_image.shape)
print("LL shape:", LL.shape)
print("cH shape:", cH.shape)
print("cV shape:", cV.shape)
print("HH shape:", HH.shape)

print("\nDWT decomposition completed!")

# 6. Display all four sub-bands
fig, axes = plt.subplots(2, 2, figsize=(9, 8))

subbands = [
    (LL, "LL - Approximation"),
    (cH, "cH - Horizontal details"),
    (cV, "cV - Vertical details"),
    (HH, "HH - Diagonal details")
]

for ax, (band, title) in zip(axes.flat, subbands):
    ax.imshow(band, cmap="gray")
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.savefig("results/dwt_decomposition.png")
plt.show()
