
import cv2
import numpy as np
import pywt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

cover_path = ROOT / "image" / "cover" / "cover.png.png"
watermarked_path = ROOT / "results" / "watermarked_image.png"
data_path = ROOT / "results" / "embedding_data.npz"
watermark_path = ROOT / "image" / "watermark" / "binary_watermark.png"

# Load embedding information
data = np.load(data_path)

original_S = data["original_S"]
U1_saved = data["U1"]
VT1_saved = data["VT1"]
af = float(data["af"])
key = float(data["key"])

# Load original cover using the same preprocessing
cover = cv2.imread(str(cover_path))
gray = cv2.cvtColor(cover, cv2.COLOR_BGR2GRAY).astype(np.float32)

LL, _ = pywt.dwt2(gray, "haar")

# Load original binary watermark
watermark = cv2.imread(
    str(watermark_path),
    cv2.IMREAD_GRAYSCALE
)
watermark = (watermark > 127).astype(np.uint8)

# Recreate the encrypted watermark
seed = int(round(key * 1_000_000_000))
rng = np.random.default_rng(seed)

random_sequence = rng.integers(
    0, 2, size=watermark.shape, dtype=np.uint8
)

encrypted = np.bitwise_xor(watermark, random_sequence)

# Recreate the modified singular-value matrix
WW = encrypted.astype(np.float32)
Temp = np.diag(original_S) + af * WW

# Recalculate its SVD
U1, S1, VT1 = np.linalg.svd(Temp, full_matrices=False)

# Load saved watermarked image
watermarked = cv2.imread(
    str(watermarked_path),
    cv2.IMREAD_GRAYSCALE
).astype(np.float32)

LL2, _ = pywt.dwt2(watermarked, "haar")

# Calculate singular values after saving the image
U2, S2, VT2 = np.linalg.svd(LL2, full_matrices=False)

print("\n========== SINGULAR VALUE COMPARISON ==========")

print("Mean absolute difference between S1 and S2:",
      np.mean(np.abs(S1 - S2)))

print("Maximum absolute difference:",
      np.max(np.abs(S1 - S2)))

print("\nRecreated Temp vs saved SVD factors:")
print("U1 reconstruction difference:",
      np.mean(np.abs(U1 - U1_saved)))

print("VT1 reconstruction difference:",
      np.mean(np.abs(VT1 - VT1_saved)))

# Compare extracted matrix before and after image saving
SN_before = U1_saved @ np.diag(S1) @ VT1_saved
WN_before = (SN_before - np.diag(original_S)) / af

SN_after = U1_saved @ np.diag(S2) @ VT1_saved
WN_after = (SN_after - np.diag(original_S)) / af

print("\nBefore image saving:")
print("Extracted value range:", WN_before.min(), WN_before.max())
print("Encrypted-bit errors:",
      np.sum((WN_before >= 0.5) != encrypted))

print("\nAfter image saving:")
print("Extracted value range:", WN_after.min(), WN_after.max())
print("Encrypted-bit errors:",
      np.sum((WN_after >= 0.5) != encrypted))
