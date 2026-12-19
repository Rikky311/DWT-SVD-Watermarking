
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

# Load embedding information
data = np.load(DATA_PATH)

original_S = data["original_S"]
U1 = data["U1"]
VT1 = data["VT1"]
key = float(data["key"])
af = float(data["af"])

# Load original watermark
watermark_image = cv2.imread(
    str(WATERMARK_PATH),
    cv2.IMREAD_GRAYSCALE
)

watermark = (watermark_image > 127).astype(np.uint8)

# Recreate encryption sequence
seed = int(round(key * 1_000_000_000))

rng = np.random.default_rng(seed)

random_sequence = rng.integers(
    0,
    2,
    size=watermark.shape,
    dtype=np.uint8
)

encrypted = np.bitwise_xor(
    watermark,
    random_sequence
)


def extract_from_image(image, label):

    # DWT
    LL, _ = pywt.dwt2(image, "haar")

    # SVD
    _, S2, _ = np.linalg.svd(
        LL,
        full_matrices=False
    )

    # Extraction calculation
    SN = U1 @ np.diag(S2) @ VT1

    WN = (SN - np.diag(original_S)) / af

    # Recover encrypted watermark
    extracted_encrypted = (WN >= 0.5).astype(np.uint8)

    # Decrypt watermark
    extracted = np.bitwise_xor(
        extracted_encrypted,
        random_sequence
    )

    errors = np.sum(extracted_encrypted != encrypted)

    print(f"\n========== {label} ==========")
    print("Image dimensions:", image.shape)
    print("Extracted value minimum:", WN.min())
    print("Extracted value maximum:", WN.max())
    print("Encrypted-bit errors:", errors)

    return extracted


# --------------------------------------------------
# FLOATING-POINT IMAGE
# --------------------------------------------------

float_image = np.load(FLOAT_PATH).astype(np.float32)

float_extracted = extract_from_image(
    float_image,
    "FLOAT IMAGE EXTRACTION"
)

# --------------------------------------------------
# PNG IMAGE
# --------------------------------------------------

png_image = cv2.imread(
    str(PNG_PATH),
    cv2.IMREAD_GRAYSCALE
).astype(np.float32)

png_extracted = extract_from_image(
    png_image,
    "PNG IMAGE EXTRACTION"
)

# --------------------------------------------------
# COMPARE RESULTS
# --------------------------------------------------

print("\n========== FINAL COMPARISON ==========")

print(
    "Differences between extracted watermarks:",
    np.sum(float_extracted != png_extracted)
)
