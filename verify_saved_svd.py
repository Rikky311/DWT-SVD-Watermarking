
import cv2
import numpy as np
import pywt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

cover_path = ROOT / "image" / "cover" / "cover.png.png"
data_path = ROOT / "results" / "embedding_data.npz"

cover = cv2.imread(str(cover_path), cv2.IMREAD_GRAYSCALE)
cover = cover.astype(np.float32)

LL, _ = pywt.dwt2(cover, "haar")

# Calculate SVD again
U, S, VT = np.linalg.svd(LL, full_matrices=False)

# Load saved SVD data
data = np.load(data_path)

saved_U = data["original_U"]
saved_VT = data["original_VT"]
saved_S = data["original_S"]

print("\n========== SAVED SVD VERIFICATION ==========")

print("U difference:",
      np.mean(np.abs(U - saved_U)))

print("VT difference:",
      np.mean(np.abs(VT - saved_VT)))

print("S difference:",
      np.mean(np.abs(S - saved_S)))

# Reconstruct using newly calculated matrices
reconstructed_new = U @ np.diag(S) @ VT

# Reconstruct using saved matrices
reconstructed_saved = saved_U @ np.diag(saved_S) @ saved_VT

print("\nNew SVD reconstruction error:",
      np.mean(np.abs(LL - reconstructed_new)))

print("Saved SVD reconstruction error:",
      np.mean(np.abs(LL - reconstructed_saved)))
