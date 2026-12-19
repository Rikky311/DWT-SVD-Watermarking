
import cv2
import numpy as np
import pywt

# 1. Load cover image
image = cv2.imread("image/cover/cover.png.png")

if image is None:
    raise FileNotFoundError("Cover image not found!")

# 2. Convert to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray_image = gray_image.astype(np.float32)

# 3. Apply Haar DWT
LL, (cH, cV, HH) = pywt.dwt2(gray_image, 'haar')

# 4. Apply SVD to LL
U, S, VT = np.linalg.svd(LL, full_matrices=False)

# 5. Display results
print("LL matrix shape:", LL.shape)
print("U matrix shape:", U.shape)
print("S vector shape:", S.shape)
print("VT matrix shape:", VT.shape)

print("\nFirst 10 singular values:")
print(S[:10])

# 6. Reconstruct LL using SVD
Sigma = np.diag(S)
reconstructed_LL = U @ Sigma @ VT

print("\nReconstruction successful!")
print("Reconstructed LL shape:", reconstructed_LL.shape)

# 7. Calculate reconstruction error
error = np.mean((LL - reconstructed_LL) ** 2)
print("Mean squared reconstruction error:", error)
