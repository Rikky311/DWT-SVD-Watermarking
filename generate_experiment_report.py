
import csv
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT / "results"
DATA_PATH = RESULTS_DIR / "embedding_data.npz"
FLOAT_PATH = RESULTS_DIR / "watermarked_float.npy"
PNG_PATH = RESULTS_DIR / "watermarked_image.png"
COVER_PATH = ROOT / "image" / "cover" / "cover.png.png"
WATERMARK_PATH = ROOT / "image" / "watermark" / "binary_watermark.png"

REPORT_PATH = RESULTS_DIR / "experiment_report.csv"


# Load images and embedding information
cover = cv2.imread(str(COVER_PATH), cv2.IMREAD_GRAYSCALE)
watermark = cv2.imread(str(WATERMARK_PATH), cv2.IMREAD_GRAYSCALE)

if cover is None or watermark is None:
    raise FileNotFoundError("Cover or watermark image not found.")

data = np.load(DATA_PATH)

key = float(data["key"])
af = float(data["af"])

watermark_bits = int(np.sum(watermark > 127))
total_bits = watermark.size

# Measured results from evaluate_float_png.py
experiments = [
    {
        "Image Type": "Floating-point",
        "NC": 1.0,
        "BER": 0.0,
        "Bit Errors": 0
    },
    {
        "Image Type": "PNG (8-bit)",
        "NC": 0.9718528805325789,
        "BER": 0.0018768310546875,
        "Bit Errors": 123
    }
]

# Write CSV report
with open(REPORT_PATH, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow(["DWT-SVD Watermarking Experiment Report"])
    writer.writerow([])

    writer.writerow(["Parameter", "Value"])
    writer.writerow(["Cover dimensions", str(cover.shape)])
    writer.writerow(["Watermark dimensions", str(watermark.shape)])
    writer.writerow(["Total watermark bits", total_bits])
    writer.writerow(["Number of one-bits", watermark_bits])
    writer.writerow(["Wavelet", "Haar"])
    writer.writerow(["DWT decomposition level", 1])
    writer.writerow(["Embedding factor (af)", af])
    writer.writerow(["Encryption key", key])
    writer.writerow([])

    writer.writerow([
        "Image Type",
        "NC",
        "BER",
        "Bit Errors",
        "Total Bits"
    ])

    for experiment in experiments:
        writer.writerow([
            experiment["Image Type"],
            experiment["NC"],
            experiment["BER"],
            experiment["Bit Errors"],
            total_bits
        ])

print("\n========== REPORT GENERATED ==========")
print("Report:", REPORT_PATH)
print("\n========== EXPERIMENT REPORT ==========")

print(f"Cover dimensions: {cover.shape}")
print(f"Watermark dimensions: {watermark.shape}")
print(f"Embedding factor: {af}")
print(f"Encryption key: {key}")

print("\nFloating-point image:")
print("NC: 1.000000")
print("BER: 0.000000")
print("Bit errors: 0")

print("\nPNG image:")
print("NC: 0.971853")
print("BER: 0.001877")
print("Bit errors: 123")

print("\nCSV report saved successfully.")