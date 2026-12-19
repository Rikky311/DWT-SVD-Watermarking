
import cv2
import numpy as np
import pywt

# Load original watermark
watermark_image = cv2.imread(
    "image/watermark/binary_watermark.png",
    cv2.IMREAD_GRAYSCALE
)

original_watermark = (
    watermark_image > 127
).astype(np.uint8)

# Load embedding information
data = np.load("results/embedding_data.npz")

S = data["original_S"]
U1 = data["U1"]
VT1 = data["VT1"]

af = float(data["af"])

# Load watermarked image
watermarked = cv2.imread(
    "results/watermarked_image.png",
    cv2.IMREAD_GRAYSCALE
).astype(np.float32)

# Recreate the same random sequence
key = 0.5
seed = int(round(key * 1_000_000_000))

rng = np.random.default_rng(seed)

random_matrix = rng.integers(
    0, 2,
    size=original_watermark.shape,
    dtype=np.uint8
)

# Expected encrypted watermark
expected_encrypted = np.bitwise_xor(
    original_watermark,
    random_matrix
)

# Repeat extraction calculations
LL1, _ = pywt.dwt2(watermarked, "haar")

_, S2, _ = np.linalg.svd(
    LL1,
    full_matrices=False
)

SN = U1 @ np.diag(S2) @ VT1

WN = (SN - np.diag(S)) / af

# Compare recovered values with expected bits
zero_values = WN[expected_encrypted == 0]
one_values = WN[expected_encrypted == 1]

print("Expected zero-bit values:")
print("Minimum:", np.min(zero_values))
print("Maximum:", np.max(zero_values))
print("Mean:", np.mean(zero_values))

print("\nExpected one-bit values:")
print("Minimum:", np.min(one_values))
print("Maximum:", np.max(one_values))
print("Mean:", np.mean(one_values))

print("\nThreshold analysis:")

for threshold in [0.1, 0.3, 0.5, 0.7, 0.9]:
    recovered = (WN >= threshold).astype(np.uint8)

    errors = np.count_nonzero(
        recovered != expected_encrypted
    )

    print(
        f"Threshold {threshold}: "
        f"{errors} encrypted-bit errors"
    )
