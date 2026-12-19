
import cv2
import numpy as np
import pywt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

cover_path = ROOT / "image" / "cover" / "cover.png.png"
watermarked_path = ROOT / "results" / "watermarked_image.png"
data_path = ROOT / "results" / "embedding_data.npz"

# Load embedding information
data = np.load(data_path)

original_S = data["original_S"]
U1 = data["U1"]
VT1 = data["VT1"]
af = float(data["af"])

# Recreate the original embedding calculation
cover = cv2.imread(str(cover_path))
gray = cv2.cvtColor(cover, cv2.COLOR_BGR2GRAY).astype(np.float32)

LL, _ = pywt.dwt2(gray, "haar")

# Load saved watermarked image
watermarked = cv2.imread(
    str(watermarked_path),
    cv2.IMREAD_GRAYSCALE
).astype(np.float32)

LL_saved, _ = pywt.dwt2(watermarked, "haar")

# Singular values
_, S_saved, _ = np.linalg.svd(
    LL_saved, full_matrices=False
)

print("\n========== PRECISION CHECK ==========")

print("Original S shape:", original_S.shape)
print("Saved S shape:", S_saved.shape)

print("\nFirst 10 original singular values:")
print(original_S[:10])

print("\nFirst 10 saved-image singular values:")
print(S_saved[:10])

difference = np.abs(original_S - S_saved)

print("\nMean singular value difference:", np.mean(difference))
print("Maximum singular value difference:", np.max(difference))
print("Minimum singular value difference:", np.min(difference))

print("\nFirst 10 singular value differences:")
print(difference[:10])
