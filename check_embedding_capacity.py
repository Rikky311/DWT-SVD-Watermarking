
import cv2
import numpy as np
import pywt

# Embedding factor from the paper's conclusion
af = 0.1

# Load cover image
cover = cv2.imread("image/cover/cover.png.png")

if cover is None:
    raise FileNotFoundError("Cover image not found!")

# Convert cover image to grayscale
gray = cv2.cvtColor(cover, cv2.COLOR_BGR2GRAY)
gray = gray.astype(np.float32)

# Apply Haar DWT
LL, (HL, LH, HH) = pywt.dwt2(gray, "haar")

# Apply SVD to LL
U, S, VT = np.linalg.svd(LL, full_matrices=False)

# Load binary watermark
watermark = cv2.imread(
    "image/watermark/binary_watermark.png",
    cv2.IMREAD_GRAYSCALE
)

if watermark is None:
    raise FileNotFoundError("Binary watermark not found!")

# Convert watermark to binary values
_, binary_watermark = cv2.threshold(
    watermark, 127, 1, cv2.THRESH_BINARY
)

# Calculate dimensions
watermark_elements = binary_watermark.size
diagonal_capacity = len(S)

print("Embedding factor:", af)
print("LL dimensions:", LL.shape)
print("Singular values:", S.shape)
print("Watermark dimensions:", binary_watermark.shape)
print("Watermark elements:", watermark_elements)
print("Diagonal capacity:", diagonal_capacity)

print("\nCapacity comparison:")

if watermark_elements <= diagonal_capacity:
    print("Watermark fits within the diagonal.")
else:
    print("Watermark does NOT fit within the diagonal.")
    print("The paper's insertion arrangement needs clarification.")
