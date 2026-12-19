
import cv2
import numpy as np

# Load image
image = cv2.imread("Image/cover/cover.png.png")

# Convert image into grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Convert image into NumPy array
image_matrix = np.array(gray_image)

print("Image matrix shape:", image_matrix.shape)
print("Data type:", image_matrix.dtype)

# Display a small part of the matrix
print("\nFirst 5 rows and 5 columns:")
print(image_matrix[:5, :5])
pixel_value = image_matrix[100, 100]
print("Pixel value at row 100, column 100:", pixel_value)

# Make a copy of the original matrix
modified_image = image_matrix.copy()

# Change one pixel
modified_image[100, 100] = 200

# Print the original and modified values
print("Original pixel:", image_matrix[100, 100])
print("Modified pixel:", modified_image[100, 100])

# Save the modified image
cv2.imwrite("image/cover/modified_cover.png", modified_image)

print("Modified image saved successfully!")
