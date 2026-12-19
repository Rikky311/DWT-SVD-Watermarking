
import cv2
import numpy as np
import pywt
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parent.parent

COVER_PATH = ROOT / "image" / "cover" / "cover.png.png"
WATERMARK_PATH = ROOT / "image" / "watermark" / "binary_watermark.png"

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

WATERMARKED_PATH = RESULTS_DIR / "watermarked_image.png"
FLOAT_PATH = RESULTS_DIR / "watermarked_float.npy"
DATA_PATH = RESULTS_DIR / "embedding_data.npz"

# Embedding parameters
key = 0.5
af = 0.1

# --------------------------------------------------
# STEP 1: Load cover image and convert to grayscale
# --------------------------------------------------

cover = cv2.imread(str(COVER_PATH))

if cover is None:
    raise FileNotFoundError(f"Cover image not found: {COVER_PATH}")

gray = cv2.cvtColor(
    cover,
    cv2.COLOR_BGR2GRAY
).astype(np.float32)

# --------------------------------------------------
# STEP 2: Load binary watermark
# --------------------------------------------------

watermark_image = cv2.imread(
    str(WATERMARK_PATH),
    cv2.IMREAD_GRAYSCALE
)

if watermark_image is None:
    raise FileNotFoundError(
        f"Watermark image not found: {WATERMARK_PATH}"
    )

watermark = (watermark_image > 127).astype(np.uint8)

# --------------------------------------------------
# STEP 3: Apply Haar DWT
# --------------------------------------------------

LL, (LH, HL, HH) = pywt.dwt2(gray, "haar")

# --------------------------------------------------
# STEP 4: Apply SVD to LL subband
# --------------------------------------------------

U, S, VT = np.linalg.svd(
    LL,
    full_matrices=False
)

S_matrix = np.diag(S)

print("SVD completed.")

# --------------------------------------------------
# STEP 5: Encrypt watermark
# --------------------------------------------------

seed = int(round(key * 1_000_000_000))

rng = np.random.default_rng(seed)

random_sequence = rng.integers(
    0,
    2,
    size=watermark.shape,
    dtype=np.uint8
)

encrypted_watermark = np.bitwise_xor(
    watermark,
    random_sequence
)

print("Watermark encryption completed.")

# --------------------------------------------------
# STEP 6: Create dummy watermark matrix
# --------------------------------------------------

WW = np.zeros(LL.shape, dtype=np.float32)

if encrypted_watermark.shape != WW.shape:
    raise ValueError(
        "Watermark dimensions must match LL dimensions "
        "for the current full-matrix implementation."
    )

WW[:, :] = encrypted_watermark

# --------------------------------------------------
# STEP 7: Modify singular-value matrix
# --------------------------------------------------

Temp = S_matrix + af * WW

# --------------------------------------------------
# STEP 8: Apply SVD to modified matrix
# --------------------------------------------------

U1, S1, VT1 = np.linalg.svd(
    Temp,
    full_matrices=False
)

print("Modified matrix SVD completed.")

# --------------------------------------------------
# STEP 9: Reconstruct modified LL
# --------------------------------------------------

modified_LL = U @ np.diag(S1) @ VT

# --------------------------------------------------
# STEP 10: Apply inverse DWT
# --------------------------------------------------

watermarked_image = pywt.idwt2(
    (modified_LL, (LH, HL, HH)),
    "haar"
)

# --------------------------------------------------
# STEP 11: Save floating-point image
# --------------------------------------------------

np.save(
    FLOAT_PATH,
    watermarked_image
)

# --------------------------------------------------
# STEP 12: Save 8-bit PNG image
# --------------------------------------------------

watermarked_uint8 = np.clip(
    np.rint(watermarked_image),
    0,
    255
).astype(np.uint8)

cv2.imwrite(
    str(WATERMARKED_PATH),
    watermarked_uint8
)

# --------------------------------------------------
# STEP 13: Save embedding information
# --------------------------------------------------

np.savez(
    DATA_PATH,
    original_S=S,
    U1=U1,
    VT1=VT1,
    original_U=U,
    original_VT=VT,
    key=key,
    af=af,
    watermark_shape=watermark.shape
)

# --------------------------------------------------
# COMPLETION
# --------------------------------------------------

print("\n========== EMBEDDING COMPLETED ==========")

print("Original cover dimensions:", gray.shape)
print("Watermark dimensions:", watermark.shape)
print("Embedding factor:", af)

print("\nSaved files:")
print("Watermarked PNG:", WATERMARKED_PATH)
print("Watermarked FLOAT:", FLOAT_PATH)
print("Embedding data:", DATA_PATH)
