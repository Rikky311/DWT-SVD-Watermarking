
import cv2
import numpy as np
import pywt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

cover_path = ROOT / "image" / "cover" / "cover.png.png"
data_path = ROOT / "results" / "embedding_data.npz"

# Use EXACTLY the same preprocessing as embed_watermark.py
cover = cv2.imread(str(cover_path))

if cover is None:
    raise FileNotFoundError(cover_path)

gray = cv2.cvtColor(cover, cv2.COLOR_BGR2GRAY)
gray = gray.astype(np.float32)

# DWT
LL, _ = pywt.dwt2(gray, "haar")

# Calculate fresh SVD
U, S, VT = np.linalg.svd(LL, full_matrices=False)

# Load saved data
data = np.load(data_path)

saved_U = data["original_U"]
saved_S = data["original_S"]
saved_VT = data["original_VT"]

# Reconstruct using fresh matrices
fresh_reconstruction = U @ np.diag(S) @ VT

# Reconstruct using saved matrices
saved_reconstruction = saved_U @ np.diag(saved_S) @ saved_VT

print("\n========== EXACT PREPROCESSING CHECK ==========")

print("Image dimensions:", gray.shape)
print("LL dimensions:", LL.shape)

print("\nFresh SVD reconstruction error:",
      np.mean(np.abs(LL - fresh_reconstruction)))

print("Saved SVD reconstruction error:",
      np.mean(np.abs(LL - saved_reconstruction)))

print("\nMean singular-value difference:",
      np.mean(np.abs(S - saved_S)))

print("Maximum singular-value difference:",
      np.max(np.abs(S - saved_S)))

print("\nSaved U shape:", saved_U.shape)
print("Saved VT shape:", saved_VT.shape)
