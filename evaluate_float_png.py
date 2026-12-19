
import cv2
import numpy as np
import pywt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FLOAT_PATH = ROOT / "results" / "watermarked_float.npy"
PNG_PATH = ROOT / "results" / "watermarked_image.png"
DATA_PATH = ROOT / "results" / "embedding_data.npz"

WATERMARK_PATH = (
    ROOT / "image" / "watermark" / "binary_watermark.png"
)


# --------------------------------------------------
# LOAD ORIGINAL WATERMARK
# --------------------------------------------------

watermark_image = cv2.imread(
    str(WATERMARK_PATH),
    cv2.IMREAD_GRAYSCALE
)

if watermark_image is None:
    raise FileNotFoundError("Original watermark not found.")

original_watermark = (
    watermark_image > 127
).astype(np.uint8)


# --------------------------------------------------
# LOAD EMBEDDING INFORMATION
# --------------------------------------------------

data = np.load(DATA_PATH)

original_S = data["original_S"]
U1 = data["U1"]
VT1 = data["VT1"]

key = float(data["key"])
af = float(data["af"])


# --------------------------------------------------
# RECREATE ENCRYPTION SEQUENCE
# --------------------------------------------------

seed = int(round(key * 1_000_000_000))

rng = np.random.default_rng(seed)

random_sequence = rng.integers(
    0,
    2,
    size=original_watermark.shape,
    dtype=np.uint8
)


# --------------------------------------------------
# EXTRACTION FUNCTION
# --------------------------------------------------

def extract_watermark(image):

    LL, _ = pywt.dwt2(image, "haar")

    _, S2, _ = np.linalg.svd(
        LL,
        full_matrices=False
    )

    SN = U1 @ np.diag(S2) @ VT1

    WN = (SN - np.diag(original_S)) / af

    encrypted_watermark = (
        WN >= 0.5
    ).astype(np.uint8)

    extracted_watermark = np.bitwise_xor(
        encrypted_watermark,
        random_sequence
    )

    return extracted_watermark


# --------------------------------------------------
# EVALUATION FUNCTION
# --------------------------------------------------

def evaluate(original, extracted):

    if original.shape != extracted.shape:
        raise ValueError("Watermark dimensions do not match.")

    original_float = original.astype(np.float64)
    extracted_float = extracted.astype(np.float64)

    numerator = np.sum(
        original_float * extracted_float
    )

    denominator = np.sqrt(
        np.sum(original_float ** 2) *
        np.sum(extracted_float ** 2)
    )

    nc = numerator / denominator if denominator != 0 else 0

    errors = np.sum(original != extracted)

    total_bits = original.size

    ber = errors / total_bits

    return nc, ber, errors


# --------------------------------------------------
# FLOATING-POINT IMAGE EVALUATION
# --------------------------------------------------

float_image = np.load(
    FLOAT_PATH
).astype(np.float32)

float_extracted = extract_watermark(float_image)

float_nc, float_ber, float_errors = evaluate(
    original_watermark,
    float_extracted
)


# --------------------------------------------------
# PNG IMAGE EVALUATION
# --------------------------------------------------

png_image = cv2.imread(
    str(PNG_PATH),
    cv2.IMREAD_GRAYSCALE
).astype(np.float32)

png_extracted = extract_watermark(png_image)

png_nc, png_ber, png_errors = evaluate(
    original_watermark,
    png_extracted
)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\n========== WATERMARK EVALUATION ==========")

print("\nFLOATING-POINT IMAGE")
print("------------------------------")
print("NC:", float_nc)
print("BER:", float_ber)
print("Bit errors:", float_errors)

print("\nPNG IMAGE")
print("------------------------------")
print("NC:", png_nc)
print("BER:", png_ber)
print("Bit errors:", png_errors)

print("\n========== COMPARISON ==========")

print(
    "NC difference:",
    float_nc - png_nc
)

print(
    "BER difference:",
    png_ber - float_ber
)

print(
    "Additional PNG errors:",
    png_errors - float_errors
)
