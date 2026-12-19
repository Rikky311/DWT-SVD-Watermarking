
import cv2
import numpy as np
import pywt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

cover_path = ROOT / "image" / "cover" / "cover.png.png"
watermarked_path = ROOT / "results" / "watermarked_image.png"

cover = cv2.imread(str(cover_path), cv2.IMREAD_GRAYSCALE)
watermarked = cv2.imread(str(watermarked_path), cv2.IMREAD_GRAYSCALE)

if cover is None or watermarked is None:
    raise FileNotFoundError("Could not load one of the images.")

cover = cover.astype(np.float32)
watermarked = watermarked.astype(np.float32)

# Original LL subband
LL, _ = pywt.dwt2(cover, "haar")

# Original SVD
U, S, VT = np.linalg.svd(LL, full_matrices=False)

# Recreate embedding exactly
watermark = cv2.imread(
    str(ROOT / "image" / "watermark" / "binary_watermark.png"),
    cv2.IMREAD_GRAYSCALE
)

watermark = (watermark > 127).astype(np.uint8)

key = 0.5
af = 0.1

seed = int(round(key * 1_000_000_000))
rng = np.random.default_rng(seed)

random_sequence = rng.integers(
    0, 2, size=watermark.shape, dtype=np.uint8
)

encrypted = np.bitwise_xor(
    watermark, random_sequence
).astype(np.float32)

Temp = np.diag(S) + af * encrypted
U1, S1, VT1 = np.linalg.svd(Temp, full_matrices=False)

# Baseline reconstruction
expected_LL = U @ np.diag(S1) @ VT

# LL recovered from saved watermarked image
recovered_LL, _ = pywt.dwt2(watermarked, "haar")

difference = expected_LL - recovered_LL

print("\n========== BASELINE RECONSTRUCTION CHECK ==========")
print("Expected LL range:", expected_LL.min(), expected_LL.max())
print("Recovered LL range:", recovered_LL.min(), recovered_LL.max())
print("Mean absolute LL difference:", np.mean(np.abs(difference)))
print("Maximum absolute LL difference:", np.max(np.abs(difference)))
print("Mean squared LL difference:", np.mean(difference ** 2))
