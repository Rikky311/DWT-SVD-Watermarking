

import cv2
import numpy as np
import pywt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = ROOT / "results" / "watermarked_image.png"
ATTACK_DIR = ROOT / "results" / "attacks"
ATTACK_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = ATTACK_DIR / "gaussian_m001_v001.png"
DATA_PATH = ROOT / "results" / "embedding_data.npz"
WATERMARK_PATH = ROOT / "image" / "watermark" / "binary_watermark.png"

# Gaussian noise parameters
mean = 0.01
variance = 0.01
random_seed = 42

# STEP 1: Load watermarked image
image = cv2.imread(str(INPUT_PATH), cv2.IMREAD_GRAYSCALE)

if image is None:
    raise FileNotFoundError("Watermarked image not found.")

image_float = image.astype(np.float32) / 255.0

# STEP 2: Generate Gaussian noise
rng = np.random.default_rng(random_seed)

noise = rng.normal(
    loc=mean,
    scale=np.sqrt(variance),
    size=image_float.shape
).astype(np.float32)

# STEP 3: Apply noise
attacked_float = image_float + noise
attacked_float = np.clip(attacked_float, 0.0, 1.0)

attacked_image = np.rint(
    attacked_float * 255
).astype(np.uint8)

# STEP 4: Save attacked image
if not cv2.imwrite(str(OUTPUT_PATH), attacked_image):
    raise IOError("Could not save attacked image.")

print("Gaussian noise attack completed.")
print("Mean:", mean)
print("Variance:", variance)

# STEP 5: Load embedding information
data = np.load(DATA_PATH)

original_S = data["original_S"]
U1 = data["U1"]
VT1 = data["VT1"]

key = float(data["key"])
af = float(data["af"])

# STEP 6: Extract watermark
attacked_loaded = cv2.imread(
    str(OUTPUT_PATH),
    cv2.IMREAD_GRAYSCALE
)

if attacked_loaded is None:
    raise FileNotFoundError("Attacked image could not be loaded.")

attacked_float = attacked_loaded.astype(np.float32)

LL2, _ = pywt.dwt2(attacked_float, "haar")

_, S2, _ = np.linalg.svd(
    LL2,
    full_matrices=False
)

SN = U1 @ np.diag(S2) @ VT1
WN = (SN - np.diag(original_S)) / af

encrypted_extracted = (WN >= 0.5).astype(np.uint8)

# STEP 7: Load original watermark
watermark_image = cv2.imread(
    str(WATERMARK_PATH),
    cv2.IMREAD_GRAYSCALE
)

if watermark_image is None:
    raise FileNotFoundError("Original watermark not found.")

original_watermark = (
    watermark_image > 127
).astype(np.uint8)

# STEP 8: Decrypt using the original encryption sequence
seed = int(round(key * 1_000_000_000))
rng = np.random.default_rng(seed)

random_binary = rng.integers(
    0,
    2,
    size=original_watermark.shape,
    dtype=np.uint8
)

extracted_watermark = np.bitwise_xor(
    encrypted_extracted,
    random_binary
)

# STEP 9: Calculate NC and BER
original_float = original_watermark.astype(np.float64)
extracted_float = extracted_watermark.astype(np.float64)

numerator = np.sum(original_float * extracted_float)

denominator = np.sqrt(
    np.sum(original_float ** 2) *
    np.sum(extracted_float ** 2)
)

NC = numerator / denominator if denominator != 0 else 0

errors = np.sum(original_watermark != extracted_watermark)
BER = errors / original_watermark.size

# STEP 10: Save extracted watermark
EXTRACTED_PATH = ATTACK_DIR / "gaussian_extracted_watermark.png"

cv2.imwrite(
    str(EXTRACTED_PATH),
    extracted_watermark * 255
)

# RESULTS
print("\n========== GAUSSIAN ATTACK RESULTS ==========")
print("Mean:", mean)
print("Variance:", variance)
print("Random sequence seed:", seed)
print("Original watermark dimensions:", original_watermark.shape)
print("Extracted watermark dimensions:", extracted_watermark.shape)
print("Total bit errors:", errors)
print("NC:", NC)
print("BER:", BER)

print("\nAttacked image saved:", OUTPUT_PATH)
print("Extracted watermark saved:", EXTRACTED_PATH)
