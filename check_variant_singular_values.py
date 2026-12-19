
import cv2
import numpy as np
import pywt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

cover_path = ROOT / "image" / "cover" / "cover.png.png"
variant_path = ROOT / "results" / "variant_watermarked_image.png"
watermark_path = ROOT / "image" / "watermark" / "binary_watermark.png"

# Load images
cover = cv2.imread(str(cover_path), cv2.IMREAD_GRAYSCALE)
variant = cv2.imread(str(variant_path), cv2.IMREAD_GRAYSCALE)
watermark = cv2.imread(str(watermark_path), cv2.IMREAD_GRAYSCALE)

if cover is None or variant is None or watermark is None:
    raise FileNotFoundError("One or more input images could not be loaded.")

cover = cover.astype(np.float32)
variant = variant.astype(np.float32)
watermark = (watermark > 127).astype(np.float32)

# Recreate the modified singular-value matrix
LL, _ = pywt.dwt2(cover, "haar")
U, S, VT = np.linalg.svd(LL, full_matrices=False)

key = 0.5
af = 0.1

seed = int(round(key * 1_000_000_000))
rng = np.random.default_rng(seed)

random_sequence = rng.integers(
    0, 2, size=watermark.shape, dtype=np.uint8
)

encrypted = np.bitwise_xor(
    watermark.astype(np.uint8),
    random_sequence
).astype(np.float32)

Temp = np.diag(S) + af * encrypted

U1, S1, VT1 = np.linalg.svd(Temp, full_matrices=False)

# Extract singular values from saved variant image
variant_LL, _ = pywt.dwt2(variant, "haar")
_, S2, _ = np.linalg.svd(variant_LL, full_matrices=False)

# Compare expected and recovered singular values
difference = S1 - S2

print("\n========== SINGULAR VALUE CHECK ==========")
print("Expected singular values shape:", S1.shape)
print("Recovered singular values shape:", S2.shape)

print("Mean absolute difference:", np.mean(np.abs(difference)))
print("Maximum absolute difference:", np.max(np.abs(difference)))
print("Mean squared difference:", np.mean(difference ** 2))

print("Expected singular values (first 10):")
print(S1[:10])

print("Recovered singular values (first 10):")
print(S2[:10])
