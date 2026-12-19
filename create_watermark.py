
import cv2
import numpy as np

# Create a white 256 x 256 image
watermark = np.ones((256, 256), dtype=np.uint8) * 255

# Add black text
cv2.putText(
    watermark,
    "DWT-SVD",
    (25, 135),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.3,
    0,
    3
)

# Convert grayscale watermark to binary
_, binary = cv2.threshold(
    watermark, 127, 1, cv2.THRESH_BINARY_INV
)

# Save watermark
cv2.imwrite(
    "image/watermark/watermark.png",
    watermark
)

cv2.imwrite(
    "image/watermark/binary_watermark.png",
    binary * 255
)

print("Watermark created successfully!")
print("Watermark dimensions:", binary.shape)
print("Unique values:", np.unique(binary))
