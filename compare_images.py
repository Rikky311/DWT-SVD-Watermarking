
import cv2
import matplotlib.pyplot as plt

original = cv2.imread(
    "image/cover/cover.png.png",
    cv2.IMREAD_GRAYSCALE
)

watermarked = cv2.imread(
    "results/watermarked_image.png",
    cv2.IMREAD_GRAYSCALE
)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(original, cmap="gray")
plt.title("Original Cover Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(watermarked, cmap="gray")
plt.title("Watermarked Image")
plt.axis("off")

plt.tight_layout()
plt.savefig("results/image_comparison.png")
plt.show()
