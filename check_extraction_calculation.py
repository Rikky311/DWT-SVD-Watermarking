
import cv2
import numpy as np
import pywt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

cover_path = ROOT / "image" / "cover" / "cover.png.png"
watermarked_path = ROOT / "results" / "watermarked_image.png"
data_path = ROOT / "results" / "embedding_data.npz"
watermark_path = ROOT / "image" / "watermark" / "binary_watermark.png"

# Load original cover using embedding preprocessing
cover = cv2.imread(str(cover_path))
gray = cv2.cvtColor(cover, cv2.COLOR_BGR2GRAY).astype(np.float32)

# Load watermarked image
watermarked = cv2.imread(
    str(watermarked_path),
    cv2.IMREAD_GRAYSCALE
).astype(np.float32)

# Load embedding information
data = np.load(data_path)

original_S = data["original_S"]
U1 = data["U1"]
VT1 = data["VT1"]
af = float(data["af"])

# Original LL
LL, _ = pywt.dwt2(gray, "haar")

# Watermarked LL
LL2, _ = pywt.dwt2(watermarked, "haar")

# SVD of watermarked LL
U2, S2, VT2 = np.linalg.svd(LL2, full_matrices=False)

# Extraction calculation
SN = U1 @ np.diag(S2) @ VT1
WN = (SN - np.diag(original_S)) / af

# Expected encrypted watermark
watermark = cv2.imread(
    str(watermark_path),
    cv2.IMREAD_GRAYSCALE
)
watermark = (watermark > 127).astype(np.uint8)

rng = np.random.default_rng(500000000)
random_sequence = rng.integers(
    0, 2, size=watermark.shape, dtype=np.uint8
)

encrypted = np.bitwise_xor(
    watermark, random_sequence
)

# Compare extracted continuous values with expected bits
print("\n========== EXTRACTION CALCULATION CHECK ==========")

print("Original LL shape:", LL.shape)
print("Watermarked LL shape:", LL2.shape)
print("Extracted matrix shape:", WN.shape)

print("\nOriginal S range:", original_S.min(), original_S.max())
print("Watermarked S range:", S2.min(), S2.max())

print("\nExtracted values range:", WN.min(), WN.max())

print("\nExpected encrypted zero-bit mean:",
      np.mean(WN[encrypted == 0]))

print("Expected encrypted one-bit mean:",
      np.mean(WN[encrypted == 1]))

print("\nExtracted encrypted-bit errors at threshold 0.5:",
      np.sum((WN >= 0.5) != encrypted))
