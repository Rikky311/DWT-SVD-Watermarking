# DWT-SVD Image Watermarking

## Project Overview

This project implements a Digital Image Watermarking technique based on Discrete Wavelet Transform (DWT) and Singular Value Decomposition (SVD).

The implementation follows the watermark embedding and extraction procedure described in the associated research paper.

The project investigates watermark imperceptibility and robustness against image distortions.

## Methodology

The implemented approach includes:

1. Conversion of the cover image into grayscale.
2. Haar Discrete Wavelet Transform (DWT).
3. Singular Value Decomposition (SVD) of the LL sub-band.
4. XOR-based watermark encryption using a pseudo-random binary sequence.
5. Modification of singular values using the embedding strength parameter.
6. Inverse SVD and inverse DWT to reconstruct the watermarked image.
7. Watermark extraction and decryption.

## Technologies Used

- Python
- NumPy
- OpenCV
- PyWavelets
- Matplotlib

## Project Structure

```text
DWT-SVD-Watermarking/
│
├── image/
│   ├── cover/
│   └── watermark/
│
├── src/
│   ├── embed_watermark.py
│   ├── extract_watermark.py
│   ├── attack_gaussian.py
│   ├── attack_salt_pepper.py
│   ├── attack_speckle.py
│   └── evaluate_thesis_metrics.py
│
├── results/
│   ├── attacks/
│   └── thesis_metrics_comparison.csv
│
├── tests/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd DWT-SVD-Watermarking
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the Implementation

Run the following commands from the project root directory.

### 1. Embed the watermark

```bash
python src/embed_watermark.py
```

### 2. Extract the watermark

```bash
python src/extract_watermark.py
```

### 3. Apply image distortions

Gaussian noise:

```bash
python src/attack_gaussian.py
```

Salt and Pepper noise:

```bash
python src/attack_salt_pepper.py
```

Speckle noise:

```bash
python src/attack_speckle.py
```

### 4. Evaluate experimental results

```bash
python src/evaluate_thesis_metrics.py
```

## Experimental Results

### Cover Image Quality

| Metric | Result |
|---|---:|
| MSE | 90.33069229 |
| PSNR | 28.572450 dB |

### Watermark Extraction Results

| Attack | MSE | NC | Bit Errors | BER |
|---|---:|---:|---:|---:|
| Clean | 0.00187683 | 0.99809614 | 123 | 0.00187683 |
| Gaussian | 0.00326538 | 0.99809614 | 214 | 0.00326538 |

*Note: Results correspond to the current experimental run.*

These results are from the current experimental run and may depend on the input images and experimental parameters.

## Limitations

- Extraction uses embedding information saved during the embedding stage.
- Experimental performance depends on the type and strength of image distortion.
- Further evaluation under additional image processing conditions may be useful.

## Future Work

- Additional robustness experiments.
- Comparative evaluation with other watermarking approaches.
- Improved experimental visualization.
- Further investigation of watermark extraction performance.

## Research Note

This repository is intended for academic and research purposes. The implementation is based on the associated published research methodology.