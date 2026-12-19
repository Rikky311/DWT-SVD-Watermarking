
import os
import cv2

print("Current location:")
print(os.getcwd())

print("\nDoes Image folder exist?")
print(os.path.exists("Image"))

print("\nDoes cover folder exist?")
print(os.path.exists("Image/cover"))

print("\nFiles inside cover folder:")

if os.path.exists("Image/cover"):
    print(os.listdir("Image/cover"))

# Try loading the image
image = cv2.imread("Image/cover/cover.png.png")

if image is not None:
    print("\nSUCCESS! Image loaded.")
    print("Image dimensions:", image.shape)
else:
    print("\nImage could not be loaded.")
