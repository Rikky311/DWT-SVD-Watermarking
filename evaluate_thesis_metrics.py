
import cv2
import numpy as np
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

COVER_PATH = ROOT / "image" / "cover" / "cover.png.png"
WATERMARKED_PATH = ROOT / "results" / "watermarked_image.png"
ORIGINAL_WATERMARK_PATH = (
    ROOT / "image" / "watermark" / "binary_watermark.png"
)

RESULTS_DIR = ROOT / "results"
OUTPUT_CSV = RESULTS_DIR / "thesis_metrics_comparison.csv"

# Existing decrypted watermark extraction results
EXPERIMENTS = {
    "Clean": RESULTS_DIR / "extracted_watermark.png",
    "Gaussian": RESULTS_DIR / "attacks" / "gaussian_extracted_watermark.png",
    "Salt_Pepper": RESULTS_DIR / "attacks" / "salt_pepper_extracted_watermark.png",
    "Speckle": RESULTS_DIR / "attacks" / "speckle_extracted_watermark.png",
}


def load_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(f"Image not found: {path}")

    return image


# --------------------------------------------------
# STEP 1: Calculate cover-image MSE and PSNR
# --------------------------------------------------

cover = load_gray(COVER_PATH).astype(np.float64)
watermarked = load_gray(WATERMARKED_PATH).astype(np.float64)

if cover.shape != watermarked.shape:
    raise ValueError("Cover and watermarked image dimensions differ.")

cover_mse = np.mean((cover - watermarked) ** 2)

if cover_mse == 0:
    cover_psnr = float("inf")
else:
    cover_psnr = 10 * np.log10((255 ** 2) / cover_mse)


# --------------------------------------------------
# STEP 2: Load original binary watermark
# --------------------------------------------------

original_image = load_gray(ORIGINAL_WATERMARK_PATH)
original = (original_image > 127).astype(np.float64)

original_energy = np.sum(original ** 2)

if original_energy == 0:
    raise ValueError("Original watermark contains no foreground pixels.")


# --------------------------------------------------
# STEP 3: Evaluate each extracted watermark
# --------------------------------------------------

rows = []

for experiment, path in EXPERIMENTS.items():

    extracted_image = load_gray(path)

    if extracted_image.shape != original.shape:
        raise ValueError(
            f"{experiment}: watermark dimensions do not match."
        )

    extracted = (extracted_image > 127).astype(np.float64)

    # MSE equation from the published paper
    mse = np.mean((original - extracted) ** 2)

    # NC equation from the published paper
    nc = np.sum(original * extracted) / original_energy

    # Additional diagnostic metric
    bit_errors = np.count_nonzero(original != extracted)
    ber = bit_errors / original.size

    rows.append({
        "Experiment": experiment,
        "MSE": mse,
        "NC": nc,
        "Bit_Errors": bit_errors,
        "BER": ber,
        "Cover_MSE": cover_mse,
        "Cover_PSNR_dB": cover_psnr
    })


# --------------------------------------------------
# STEP 4: Save results separately
# --------------------------------------------------

with open(OUTPUT_CSV, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)


# --------------------------------------------------
# STEP 5: Display results
# --------------------------------------------------

print("\n========== THESIS METRICS ==========")

print(f"Cover image MSE: {cover_mse:.8f}")
print(f"Cover image PSNR: {cover_psnr:.6f} dB")

print("\nWatermark extraction results:")

for row in rows:
    print(f"\n{row['Experiment']}")
    print(f"MSE: {row['MSE']:.8f}")
    print(f"NC: {row['NC']:.8f}")
    print(f"Bit errors: {row['Bit_Errors']}")
    print(f"BER: {row['BER']:.8f}")

print("\nSaved comparison:")
print(OUTPUT_CSV)
