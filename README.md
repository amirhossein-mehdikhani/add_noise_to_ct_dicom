# CT DICOM Noise Synthesis Pipeline

Production-ready Python pipeline to generate synthetic noisy CT DICOM slices from clean CT images stored in HU calibration space.

## What it does

- Reads DICOM files recursively from an input directory.
- Converts stored pixels to HU using:
  - `HU = pixel_array * RescaleSlope + RescaleIntercept`
- Applies configurable noise models:
  - Gaussian (additive)
  - Poisson quantum noise (Beer-Lambert attenuation/intensity approximation)
  - Optional speckle (multiplicative)
- Optional low-dose CT simulation (Poisson-Gaussian approximation).
- Clips HU values to a valid CT range.
- Converts HU back to original stored pixel representation.
- Preserves original metadata and UIDs (only `PixelData` is modified).
- Supports deterministic output with seed, logging, batch processing, and tqdm progress.
- Optional paired output layout for supervised denoising:
  - `clean/`
  - `noisy/`

## Files

- `dicom_ct_noise_pipeline.py` : Main pipeline script.
- `requirements.txt` : Python dependencies.

## Installation

```bash
python3 -m pip install -r requirements.txt
```

For compressed DICOM transfer syntaxes (e.g., JPEG Lossless `1.2.840.10008.1.2.4.70`), install a pixel data decoder:

```bash
python3 -m pip install pylibjpeg pylibjpeg-libjpeg
```

## Basic usage

```bash
python3 dicom_ct_noise_pipeline.py \
  --input-dir /path/to/clean_dicom \
  --output-dir /path/to/output \
  --noise-level medium \
  --seed 42
```

## Paired clean/noisy dataset output

```bash
python3 dicom_ct_noise_pipeline.py \
  --input-dir /path/to/clean_dicom \
  --output-dir /path/to/output_paired \
  --paired-dataset \
  --noise-level medium \
  --seed 42
```

Output structure:

```text
output_paired/
  clean/
  noisy/
```

## Example: Gaussian + Poisson + Speckle

```bash
python3 dicom_ct_noise_pipeline.py \
  --input-dir /path/to/clean_dicom \
  --output-dir /path/to/output \
  --noise-level high \
  --gaussian-std-range-hu 5 50 \
  --enable-speckle \
  --speckle-std 0.02 \
  --seed 1234
```

## Example: Low-dose simulation

```bash
python3 dicom_ct_noise_pipeline.py \
  --input-dir /path/to/clean_dicom \
  --output-dir /path/to/output_lowdose \
  --simulate-low-dose \
  --lowdose-dose-ratio 0.2 \
  --lowdose-full-dose-photons 300000 \
  --lowdose-path-length-mm 1.0 \
  --lowdose-electronic-noise-std-counts 2.0 \
  --noise-level high \
  --seed 42
```

## Noise controls

- Preset intensity:
  - `--noise-level low|medium|high`
- Numeric override:
  - `--noise-scale <float>` (overrides `--noise-level`)

Enable/disable components:

- Gaussian enabled by default; disable with `--disable-gaussian`
- Poisson enabled by default; disable with `--disable-poisson`
- Speckle disabled by default; enable with `--enable-speckle`

## Safety and robustness

- Corrupted/unreadable DICOM files are skipped with warning logs.
- Multi-frame images are skipped (pipeline targets 2D slices).
- By default, only CT modality is processed. Use `--allow-non-ct` to relax this.
- Existing outputs are not overwritten unless `--overwrite` is set.

## Logging

```bash
python3 dicom_ct_noise_pipeline.py \
  --input-dir /path/to/clean_dicom \
  --output-dir /path/to/output \
  --log-level INFO \
  --log-file /path/to/run.log
```

## Full CLI help

```bash
python3 dicom_ct_noise_pipeline.py --help
```

## Notes

- This project implements a practical low-dose approximation model, not full projection-domain CT physics/reconstruction.
- For strict physical realism, integrate scanner geometry, forward projection, and iterative/FBP reconstruction in a dedicated simulation stack.
