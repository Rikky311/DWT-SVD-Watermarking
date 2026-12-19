
import cv2
import numpy as np
import pywt
from pathlib import Path

# --------------------------------------------------
# 1. File paths and settings
# --------------------------------------------------

WATERMARKED_PATH = "results/watermarked_image.png"
ORIGINAL_WATERMARK_PATH = "image/watermark/binary_watermark.png"
EMBEDDING_DATA_PATH = "results/embedding_data.npz"

EXTRACTED_ENCRYPTED_PATH = "results/extracted_encrypted_watermark.png"
EXTRACTED_WATERMARK_PATH = "results/extracted_watermark.png"

af = 0.1
WAVELET = "haar"


# --------------------------------------------------
# 2. Accept decipher key
# --------------------------------------------------

key_input = input(
    "Enter the decipher key used during embedding [0.5]: "
).strip()

key = 0.5 if key_input == "" else float(key_input)

if not 0 <= key <= 1:
    raise ValueError("Key must be between 0 and 1.")

seed = int(round(key * 1_000_000_000))

rng = np.random.default_rng(seed)


# --------------------------------------------------
# 3. Load watermarked image
# --------------------------------------------------

watermarked = cv2.imread(
    WATERMARKED_PATH,
    cv2.IMREAD_GRAYSCALE
)

if watermarked is None:
    raise FileNotFoundError("Watermarked image not found.")

watermarked = watermarked.astype(np.float32)


# --------------------------------------------------
# 4. Load saved embedding information
# --------------------------------------------------

data = np.load(EMBEDDING_DATA_PATH)

original_S = data["original_S"]
U1 = data["U1"]
VT1 = data["VT1"]

original_shape = tuple(data["watermark_shape"])

S_matrix = np.diag(original_S)

print("\nEmbedding information loaded.")


# --------------------------------------------------
# 5. Apply DWT to watermarked image
# --------------------------------------------------

LL1, (HL1, LH1, HH1) = pywt.dwt2(
    watermarked,
    WAVELET
)

print("Watermarked LL dimensions:", LL1.shape)


# --------------------------------------------------
# 6. Apply SVD to watermarked LL
# --------------------------------------------------

U2, S2, VT2 = np.linalg.svd(
    LL1,
    full_matrices=False
)

print("Extraction SVD completed.")


# --------------------------------------------------
# 7. Reconstruct SN using saved U1 and V1
# --------------------------------------------------

SN = U1 @ np.diag(S2) @ VT1


# --------------------------------------------------
# 8. Extract encrypted watermark
# --------------------------------------------------

WN = (SN - S_matrix) / af

print("Encrypted watermark extracted.")
print("Extracted matrix dimensions:", WN.shape)
print("Extracted values minimum:", np.min(WN))
print("Extracted values maximum:", np.max(WN))


# --------------------------------------------------
# 9. Convert extracted values into binary
# --------------------------------------------------

# Implementation choice: threshold 0.5.
# The paper does not specify a threshold.

encrypted_bits = (WN >= 0.5).astype(np.uint8)


# --------------------------------------------------
# 10. Generate the same random binary sequence
# --------------------------------------------------

random_matrix = rng.integers(
    0,
    2,
    size=original_shape,
    dtype=np.uint8
)


# --------------------------------------------------
# 11. Decrypt watermark using XOR
# --------------------------------------------------

extracted_watermark = np.bitwise_xor(
    encrypted_bits,
    random_matrix
)


# --------------------------------------------------
# 12. Save extracted watermark images
# --------------------------------------------------

Path("results").mkdir(exist_ok=True)

cv2.imwrite(
    EXTRACTED_ENCRYPTED_PATH,
    encrypted_bits * 255
)

cv2.imwrite(
    EXTRACTED_WATERMARK_PATH,
    extracted_watermark * 255
)

print("\nWatermark decryption completed.")


# --------------------------------------------------
# 13. Compare with original watermark
# --------------------------------------------------

original_image = cv2.imread(
    ORIGINAL_WATERMARK_PATH,
    cv2.IMREAD_GRAYSCALE
)

if original_image is None:
    raise FileNotFoundError("Original watermark not found.")

original_watermark = (
    original_image > 127
).astype(np.uint8)

if original_watermark.shape != extracted_watermark.shape:
    raise ValueError("Watermark dimensions do not match.")

# Bit Error Rate
ber = np.mean(
    original_watermark != extracted_watermark
)
# Normalized Correlation
original_float = original_watermark.astype(np.float64)
extracted_float = extracted_watermark.astype(np.float64)

denominator = (
    np.sqrt(np.sum(original_float ** 2))
    * np.sqrt(np.sum(extracted_float ** 2))
)

if denominator == 0:
    nc = 0.0
else:
    nc = np.sum(
        original_float * extracted_float
    ) / denominator
# --------------------------------------------------
# 14. Display results
# --------------------------------------------------

print("\n========== EXTRACTION RESULTS ==========")

print("Original watermark dimensions:",
      original_watermark.shape)

print("Extracted watermark dimensions:",
      extracted_watermark.shape)

print("Normalized Correlation (NC):", nc)
print("Bit Error Rate (BER):", ber)

print("\nExtracted watermark saved:")
print(EXTRACTED_WATERMARK_PATH)
