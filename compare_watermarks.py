
import cv2
import numpy as np
import matplotlib.pyplot as plt

original = cv2.imread(
    "image/watermark/binary_watermark.png",
    cv2.IMREAD_GRAYSCALE
)

extracted = cv2.imread(
    "results/extracted_watermark.png",
    cv2.IMREAD_GRAYSCALE
)

if original is None or extracted is None:
    raise FileNotFoundError("Could not load watermark images.")

# Identify positions where the bits differ
difference = (original > 127) != (extracted > 127)

print("Total pixels:", difference.size)
print("Different pixels:", np.count_nonzero(difference))

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(original, cmap="gray")
plt.title("Original Watermark")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(extracted, cmap="gray")
plt.title("Extracted Watermark")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(difference, cmap="gray")
plt.title("Difference")
plt.axis("off")

plt.tight_layout()
plt.savefig("results/watermark_comparison.png")
plt.show()
