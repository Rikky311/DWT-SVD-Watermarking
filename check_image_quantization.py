
import cv2
import numpy as np
import pywt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

cover_path = ROOT / "image" / "cover" / "cover.png.png"
output_path = ROOT / "results" / "watermarked_image.png"

cover = cv2.imread(str(cover_path), cv2.IMREAD_GRAYSCALE)
cover = cover.astype(np.float32)

LL, (HL, LH, HH) = pywt.dwt2(cover, "haar")

U, S, VT = np.linalg.svd(LL, full_matrices=False)

data = np.load(ROOT / "results" / "embedding_data.npz")

S_matrix = np.diag(S)
U1 = data["U1"]
VT1 = data["VT1"]
S1 = np.linalg.svd(
    S_matrix + 0.1 * np.zeros_like(S_matrix),
    full_matrices=False
)[1]

# Recreate the actual modified singular values
watermark = cv2.imread(
    str(ROOT / "image" / "watermark" / "binary_watermark.png"),
    cv2.IMREAD_GRAYSCALE
)
watermark = (watermark > 127).astype(np.uint8)

rng = np.random.default_rng(int(round(0.5 * 1_000_000_000)))
random_sequence = rng.integers(
    0, 2, size=watermark.shape, dtype=np.uint8
)
encrypted = np.bitwise_xor(watermark, random_sequence).astype(np.float32)

Temp = S_matrix + 0.1 * encrypted
_, S1, _ = np.linalg.svd(Temp, full_matrices=False)

modified_LL = U @ np.diag(S1) @ VT

# Reconstruct floating-point image
floating_image = pywt.idwt2(
    (modified_LL, (HL, LH, HH)), "haar"
)[:cover.shape[0], :cover.shape[1]]

# Compare before and after uint8 conversion
rounded_image = np.clip(
    floating_image, 0, 255
).astype(np.uint8)

print("Floating image minimum:", floating_image.min())
print("Floating image maximum:", floating_image.max())

print("Pixels below 0:", np.sum(floating_image < 0))
print("Pixels above 255:", np.sum(floating_image > 255))

print("Mean absolute rounding difference:",
      np.mean(np.abs(floating_image - rounded_image.astype(np.float32))))

print("Maximum rounding difference:",
      np.max(np.abs(floating_image - rounded_image.astype(np.float32))))

# Compare reconstructed LL before and after saving
LL_before, _ = pywt.dwt2(floating_image, "haar")
LL_after, _ = pywt.dwt2(rounded_image.astype(np.float32), "haar")

print("LL difference before/after conversion:",
      np.mean(np.abs(LL_before - LL_after)))
