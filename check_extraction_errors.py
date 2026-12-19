
import cv2
import numpy as np

original = cv2.imread(
    "image/watermark/binary_watermark.png",
    cv2.IMREAD_GRAYSCALE
)

extracted = cv2.imread(
    "results/extracted_watermark.png",
    cv2.IMREAD_GRAYSCALE
)

original = original > 127
extracted = extracted > 127

difference = original != extracted

# Find all mismatching pixel coordinates
rows, cols = np.where(difference)

# Check errors on and away from the main diagonal
diagonal_errors = np.sum(rows == cols)
other_errors = np.sum(rows != cols)

print("Total mismatching pixels:", len(rows))
print("Errors on main diagonal:", diagonal_errors)
print("Errors outside main diagonal:", other_errors)

print("\nFirst 20 error coordinates:")
for r, c in list(zip(rows, cols))[:20]:
    print(f"Row: {r}, Column: {c}")
