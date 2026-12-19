

import cv2
import numpy as np
import pywt
import csv
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "results" / "embedding_data.npz"
WATERMARK_PATH = PROJECT_DIR / "image" / "watermark" / "binary_watermark.png"

RESULTS_DIR = PROJECT_DIR / "results"

# All existing attack images
ATTACKS = {
    "Gaussian_m0_v001": "gaussian_m0_v001.png",
    "Gaussian_m0_v002": "gaussian_m0_v002.png",
    "Gaussian_m001_v001": "gaussian_m001_v001.png",

    "Salt_Pepper_d01": "salt_pepper_d01.png",
    "Salt_Pepper_d03": "salt_pepper_d03.png",
    "Salt_Pepper_d05": "salt_pepper_d05.png",

    "Speckle_v01": "speckle_v01.png",
    "Speckle_v02": "speckle_v02.png",
    "Speckle_v05": "speckle_v05.png"
}

ATTACK_DIR = RESULTS_DIR / "attacks"

# Load original watermark
original = cv2.imread(
    str(WATERMARK_PATH),
    cv2.IMREAD_GRAYSCALE
)

if original is None:
    raise FileNotFoundError("Original watermark not found.")

original = (original > 127).astype(np.uint8)

# Load embedding information
data = np.load(DATA_PATH)

original_S = data["original_S"]
U1 = data["U1"]
VT1 = data["VT1"]

key = float(data["key"])
af = float(data["af"])

# Recreate embedding random sequence
seed = int(round(key * 1_000_000_000))
rng = np.random.default_rng(seed)

random_binary = rng.integers(
    0, 2,
    size=original.shape,
    dtype=np.uint8
)

results = []

print("\n========== ATTACK STRENGTH ANALYSIS ==========")

print("Original watermark:", original.shape)
print("Original ones:", np.sum(original))

# Include existing clean extraction as baseline
clean_path = RESULTS_DIR / "extracted_watermark.png"

clean = cv2.imread(
    str(clean_path),
    cv2.IMREAD_GRAYSCALE
)

if clean is not None:
    clean = (clean > 127).astype(np.uint8)

    if clean.shape == original.shape:
        errors = int(np.count_nonzero(original != clean))
        ber = errors / original.size

        results.append({
            "Experiment": "Clean",
            "Bit_Errors": errors,
            "BER": ber,
            "Accuracy_Percent": (1 - ber) * 100
        })

        print("\nClean baseline BER:", ber)

# Process all attack images
for attack_name, filename in ATTACKS.items():

    image_path = ATTACK_DIR / filename

    attacked_image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if attacked_image is None:
        print(f"\n{attack_name}: FILE NOT FOUND")
        continue

    attacked_float = attacked_image.astype(np.float32)

    # Haar DWT
    LL, _ = pywt.dwt2(
        attacked_float,
        "haar"
    )

    # SVD
    U2, S2, VT2 = np.linalg.svd(
        LL,
        full_matrices=False
    )

    # Original thesis extraction procedure
    SN = U1 @ np.diag(S2) @ VT1

    WN = (SN - np.diag(original_S)) / af

    encrypted = (WN >= 0.5).astype(np.uint8)

    # Decryption
    extracted = np.bitwise_xor(
        encrypted,
        random_binary
    )

    if extracted.shape != original.shape:
        raise ValueError(
            f"Dimension mismatch in {attack_name}"
        )

    # BER calculation
    errors = int(np.count_nonzero(original != extracted))

    ber = errors / original.size
    accuracy = (1 - ber) * 100

    results.append({
        "Experiment": attack_name,
        "Bit_Errors": errors,
        "BER": ber,
        "Accuracy_Percent": accuracy
    })

    print(f"\n--- {attack_name} ---")
    print("Bit errors:", errors)
    print("BER:", ber)
    print("Accuracy:", accuracy, "%")

# Save results in a NEW CSV file
report_path = RESULTS_DIR / "attack_strength_report.csv"

with open(report_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "Experiment",
            "Bit_Errors",
            "BER",
            "Accuracy_Percent"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

print("\n========== FINAL RESULTS ==========")

for result in results:
    print(
        f"{result['Experiment']:25s} "
        f"BER: {result['BER']:.6f} "
        f"Errors: {result['Bit_Errors']}"
    )

print("\nReport saved:", report_path)
print("\n========== ANALYSIS COMPLETED ==========")
