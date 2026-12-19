
import cv2
import numpy as np
import pywt
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parent.parent

cover_path = ROOT / "image" / "cover" / "cover.png.png"
watermark_path = ROOT / "image" / "watermark" / "binary_watermark.png"

output_path = ROOT / "results" / "variant_watermarked_image.png"
data_path = ROOT / "results" / "variant_embedding_data.npz"

# Parameters: same as the existing baseline
key = 0.5
af = 0.1

# Load cover image
cover = cv2.imread(str(cover_path), cv2.IMREAD_GRAYSCALE)

if cover is None:
    raise FileNotFoundError(f"Cover image not found: {cover_path}")

original_height, original_width = cover.shape
cover = cover.astype(np.float32)

# Load binary watermark
watermark = cv2.imread(str(watermark_path), cv2.IMREAD_GRAYSCALE)

if watermark is None:
    raise FileNotFoundError(f"Watermark not found: {watermark_path}")

watermark = (watermark > 127).astype(np.float32)

# DWT decomposition
LL, (HL, LH, HH) = pywt.dwt2(cover, "haar")

# SVD of LL
U, S, VT = np.linalg.svd(LL, full_matrices=False)
S_matrix = np.diag(S)

# Generate the same encryption sequence as the baseline
seed = int(round(key * 1_000_000_000))
rng = np.random.default_rng(seed)

random_sequence = rng.integers(
    0, 2, size=watermark.shape, dtype=np.uint8
)

encrypted_watermark = np.bitwise_xor(
    watermark.astype(np.uint8),
    random_sequence
).astype(np.float32)

# Check embedding capacity
if encrypted_watermark.shape != S_matrix.shape:
    raise ValueError(
        f"Watermark shape {encrypted_watermark.shape} "
        f"does not match LL singular-value matrix {S_matrix.shape}"
    )

# Embed watermark
WW = encrypted_watermark
Temp = S_matrix + af * WW

# SVD of modified matrix
U1, S1, VT1 = np.linalg.svd(Temp, full_matrices=False)

# VARIANT:
# Reconstruct using the modified singular vectors.
modified_LL = U1 @ np.diag(S1) @ VT1

# Inverse DWT
watermarked_cover = pywt.idwt2(
    (modified_LL, (HL, LH, HH)), "haar"
)

# Restore original image dimensions
watermarked_cover = watermarked_cover[:original_height, :original_width]

# Save watermarked image
watermarked_cover = np.clip(watermarked_cover, 0, 255).astype(np.uint8)

output_path.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(output_path), watermarked_cover)

# Save separate extraction information
np.savez_compressed(
    data_path,
    original_S=S,
    U1=U1,
    VT1=VT1,
    key=key,
    af=af,
    watermark_shape=watermark.shape
)

print("Variant embedding completed.")
print("Reconstruction: U1 @ diag(S1) @ VT1")
print(f"Watermarked image: {output_path}")
print(f"Embedding data: {data_path}")
