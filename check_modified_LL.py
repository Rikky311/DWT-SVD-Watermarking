
import cv2
import numpy as np
import pywt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

cover_path = ROOT / "image" / "cover" / "cover.png.png"
data_path = ROOT / "results" / "embedding_data.npz"

cover = cv2.imread(str(cover_path), cv2.IMREAD_GRAYSCALE)
cover = cover.astype(np.float32)

LL, _ = pywt.dwt2(cover, "haar")

U, S, VT = np.linalg.svd(LL, full_matrices=False)

data = np.load(data_path)

original_U = data["original_U"]
original_VT = data["original_VT"]

# Recreate modified singular values
watermark = cv2.imread(
    str(ROOT / "image" / "watermark" / "binary_watermark.png"),
    cv2.IMREAD_GRAYSCALE
)
watermark = (watermark > 127).astype(np.uint8)

rng = np.random.default_rng(500000000)
random_sequence = rng.integers(
    0, 2, size=watermark.shape, dtype=np.uint8
)

encrypted = np.bitwise_xor(
    watermark, random_sequence
).astype(np.float32)

Temp = np.diag(S) + 0.1 * encrypted
U1, S1, VT1 = np.linalg.svd(Temp, full_matrices=False)

# Baseline reconstruction
modified_LL = original_U @ np.diag(S1) @ original_VT

# Verify reconstruction using stored original vectors
reconstructed_original_LL = original_U @ np.diag(S) @ original_VT

print("\n========== MODIFIED LL CHECK ==========")
print("Original LL reconstruction error:",
      np.mean(np.abs(LL - reconstructed_original_LL)))

print("Modified LL dimensions:", modified_LL.shape)
print("Modified LL minimum:", modified_LL.min())
print("Modified LL maximum:", modified_LL.max())

print("Mean absolute modification:",
      np.mean(np.abs(modified_LL - LL)))

print("Maximum absolute modification:",
      np.max(np.abs(modified_LL - LL)))
