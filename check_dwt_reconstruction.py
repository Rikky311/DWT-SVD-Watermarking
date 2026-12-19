
import cv2
import numpy as np
import pywt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

cover_path = ROOT / "image" / "cover" / "cover.png.png"

cover = cv2.imread(str(cover_path), cv2.IMREAD_GRAYSCALE)
cover = cover.astype(np.float32)

# DWT decomposition
LL, (HL, LH, HH) = pywt.dwt2(cover, "haar")

# Reconstruct without modifying any coefficients
reconstructed = pywt.idwt2(
    (LL, (HL, LH, HH)), "haar"
)

reconstructed = reconstructed[:cover.shape[0], :cover.shape[1]]

difference = cover - reconstructed

print("\n========== DWT RECONSTRUCTION CHECK ==========")
print("Original dimensions:", cover.shape)
print("Reconstructed dimensions:", reconstructed.shape)
print("Mean absolute difference:", np.mean(np.abs(difference)))
print("Maximum absolute difference:", np.max(np.abs(difference)))
print("Mean squared error:", np.mean(difference ** 2))
