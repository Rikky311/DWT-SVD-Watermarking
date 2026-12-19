
import cv2
import numpy as np
from pathlib import Path
import pywt

# STEP 1: File paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

WATERMARKED_PATH = PROJECT_DIR / "results" / "watermarked_image.png"
WATERMARK_PATH = PROJECT_DIR / "image" / "watermark" / "binary_watermark.png"
EMBEDDING_DATA_PATH = PROJECT_DIR / "results" / "embedding_data.npz"

ATTACK_DIR = PROJECT_DIR / "results" / "attacks"
ATTACK_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = ATTACK_DIR / "speckle_v05.png"
EXTRACTED_PATH = ATTACK_DIR / "speckle_extracted_watermark.png"

# STEP 2: Attack parameters
variance = 0.5
rng = np.random.default_rng(42)

# STEP 3: Load watermarked image
image = cv2.imread(str(WATERMARKED_PATH), cv2.IMREAD_GRAYSCALE)

if image is None:
    raise FileNotFoundError("Watermarked image not found.")

# STEP 4: Apply Speckle noise
image_float = image.astype(np.float32) / 255.0

noise = rng.normal(
    loc=0.0,
    scale=np.sqrt(variance),
    size=image_float.shape
).astype(np.float32)

attacked_float = image_float + image_float * noise
attacked_float = np.clip(attacked_float, 0.0, 1.0)

attacked_image = np.round(
    attacked_float * 255
).astype(np.uint8)

if not cv2.imwrite(str(OUTPUT_PATH), attacked_image):
    raise IOError("Could not save attacked image.")

print("Speckle noise attack completed.")
print("Variance:", variance)

# STEP 5: Load original watermark
original_watermark = cv2.imread(
    str(WATERMARK_PATH),
    cv2.IMREAD_GRAYSCALE
)

if original_watermark is None:
    raise FileNotFoundError("Original watermark not found.")

original_watermark = (
    original_watermark > 127
).astype(np.uint8)

# STEP 6: Load embedding information
data = np.load(EMBEDDING_DATA_PATH)

original_S = data["original_S"]
U1 = data["U1"]
VT1 = data["VT1"]

key = float(data["key"])
af = float(data["af"])

# STEP 7: Extract watermark
attacked_float = attacked_image.astype(np.float32)

LL, _ = pywt.dwt2(attacked_float, "haar")

_, S2, _ = np.linalg.svd(
    LL,
    full_matrices=False
)

SN = U1 @ np.diag(S2) @ VT1
WN = (SN - np.diag(original_S)) / af

encrypted_watermark = (WN >= 0.5).astype(np.uint8)

# STEP 8: Decrypt using the original encryption sequence
seed = int(round(key * 1_000_000_000))

rng_key = np.random.default_rng(seed)

random_binary = rng_key.integers(
    0,
    2,
    size=original_watermark.shape,
    dtype=np.uint8
)

extracted_watermark = np.bitwise_xor(
    encrypted_watermark,
    random_binary
)

# STEP 9: Calculate evaluation metrics
errors = np.sum(original_watermark != extracted_watermark)
BER = errors / original_watermark.size

original_flat = original_watermark.flatten().astype(float)
extracted_flat = extracted_watermark.flatten().astype(float)

denominator = np.sqrt(
    np.sum(original_flat ** 2) *
    np.sum(extracted_flat ** 2)
)

NC = (
    np.sum(original_flat * extracted_flat) / denominator
    if denominator != 0 else 0
)

# STEP 10: Save extracted watermark
cv2.imwrite(
    str(EXTRACTED_PATH),
    extracted_watermark * 255
)

# RESULTS
print("\n========== SPECKLE ATTACK RESULTS ==========")
print("Variance:", variance)
print("Random sequence seed:", seed)
print("Original watermark dimensions:", original_watermark.shape)
print("Extracted watermark dimensions:", extracted_watermark.shape)
print("Total bit errors:", errors)
print("NC:", NC)
print("BER:", BER)

print("\nAttacked image saved:", OUTPUT_PATH)
print("Extracted watermark saved:", EXTRACTED_PATH)
