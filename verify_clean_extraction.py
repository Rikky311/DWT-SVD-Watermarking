
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ORIGINAL_PATH = ROOT / "image" / "watermark" / "binary_watermark.png"
EXTRACTED_PATH = ROOT / "results" / "extracted_encrypted_watermark.png"

# Load original watermark
original_image = cv2.imread(
    str(ORIGINAL_PATH), cv2.IMREAD_GRAYSCALE
)

# Load encrypted watermark extracted from the watermarked image
encrypted_image = cv2.imread(
    str(EXTRACTED_PATH), cv2.IMREAD_GRAYSCALE
)

if original_image is None or encrypted_image is None:
    raise FileNotFoundError("Required watermark image not found.")

original = (original_image > 127).astype(np.uint8)
encrypted = (encrypted_image > 127).astype(np.uint8)

if original.shape != encrypted.shape:
    raise ValueError("Watermark dimensions do not match.")

# Use the exact seed from embed_watermark.py
key = 0.5
seed = int(round(key * 1_000_000_000))

rng = np.random.default_rng(seed)

random_sequence = rng.integers(
    0, 2, size=original.shape, dtype=np.uint8
)

# Decrypt using XOR
recovered = np.bitwise_xor(encrypted, random_sequence)

# Calculate BER
errors = np.count_nonzero(original != recovered)
total_bits = original.size
ber = errors / total_bits

# Calculate NC
original_float = original.astype(np.float64)
recovered_float = recovered.astype(np.float64)

denominator = np.sqrt(
    np.sum(original_float ** 2) *
    np.sum(recovered_float ** 2)
)

nc = (
    np.sum(original_float * recovered_float) / denominator
    if denominator != 0 else 0
)

print("\n========== CLEAN EXTRACTION VERIFICATION ==========")
print("Random sequence seed:", seed)
print("Original dimensions:", original.shape)
print("Extracted dimensions:", recovered.shape)
print("Total bit errors:", errors)
print("BER:", ber)
print("NC:", nc)
print("Accuracy:", (1 - ber) * 100, "%")
