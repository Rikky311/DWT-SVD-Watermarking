
import cv2
import numpy as np

# Load binary watermark
watermark = cv2.imread(
    "image/watermark/binary_watermark.png",
    cv2.IMREAD_GRAYSCALE
)

if watermark is None:
    raise FileNotFoundError("Binary watermark not found!")

# Convert pixel values from 0,255 to 0,1
watermark = (watermark > 127).astype(np.uint8)

# Secret key (experimental value)
key = 0.5

# Generate reproducible random binary sequence
seed = int(round(key * 1_000_000_000))
rng = np.random.default_rng(seed)

random_sequence = rng.integers(
    0, 2, size=watermark.shape, dtype=np.uint8
)

# XOR encryption
encrypted_watermark = np.bitwise_xor(
    watermark, random_sequence
)

# Save encrypted watermark for inspection
cv2.imwrite(
    "image/watermark/encrypted_watermark.png",
    encrypted_watermark * 255
)

print("XOR encryption completed!")
print("Original watermark values:", np.unique(watermark))
print("Encrypted watermark values:", np.unique(encrypted_watermark))
print("Watermark dimensions:", encrypted_watermark.shape)
