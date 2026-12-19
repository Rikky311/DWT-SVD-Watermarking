
import cv2
import numpy as np
import pywt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

watermarked_path = ROOT / "results" / "variant_watermarked_image.png"
data_path = ROOT / "results" / "variant_embedding_data.npz"
original_watermark_path = ROOT / "image" / "watermark" / "binary_watermark.png"

# Load variant embedding information
data = np.load(data_path)

original_S = data["original_S"]
U1 = data["U1"]
VT1 = data["VT1"]
key = float(data["key"])
af = float(data["af"])
watermark_shape = tuple(data["watermark_shape"])

# Load watermarked image
image = cv2.imread(str(watermarked_path), cv2.IMREAD_GRAYSCALE)

if image is None:
    raise FileNotFoundError("Variant watermarked image not found.")

image = image.astype(np.float32)

# DWT
LL, _ = pywt.dwt2(image, "haar")

# SVD
U2, S2, VT2 = np.linalg.svd(LL, full_matrices=False)

# Extraction using the paper's extraction equation
SN = U1 @ np.diag(S2) @ VT1
WN = (SN - np.diag(original_S)) / af

# Convert extracted values to binary
encrypted_extracted = (WN >= 0.5).astype(np.uint8)

# Recreate encryption sequence
seed = int(round(key * 1_000_000_000))
rng = np.random.default_rng(seed)

random_sequence = rng.integers(
    0, 2, size=watermark_shape, dtype=np.uint8
)

# Decrypt
extracted = np.bitwise_xor(
    encrypted_extracted,
    random_sequence
)

# Load original watermark
original = cv2.imread(
    str(original_watermark_path),
    cv2.IMREAD_GRAYSCALE
)

if original is None:
    raise FileNotFoundError("Original watermark not found.")

original = (original > 127).astype(np.uint8)

if extracted.shape != original.shape:
    raise ValueError("Original and extracted watermark dimensions differ.")

# Calculate NC and BER
original_float = original.astype(np.float64)
extracted_float = extracted.astype(np.float64)

numerator = np.sum(original_float * extracted_float)
denominator = np.sqrt(
    np.sum(original_float ** 2) *
    np.sum(extracted_float ** 2)
)

NC = numerator / denominator if denominator else 0

BER = np.mean(original != extracted)

# Save results separately
output_path = ROOT / "results" / "variant_extracted_watermark.png"

cv2.imwrite(
    str(output_path),
    extracted * 255
)

print("\n========== VARIANT EXTRACTION RESULTS ==========")
print("Original watermark dimensions:", original.shape)
print("Extracted watermark dimensions:", extracted.shape)
print("Normalized Correlation (NC):", NC)
print("Bit Error Rate (BER):", BER)
print("Extracted watermark saved:", output_path)
