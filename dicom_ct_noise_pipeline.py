#!/usr/bin/env python3
"""Synthetic CT noise generation pipeline for DICOM slices.

This script reads DICOM CT slices, converts pixel data to HU, applies one or
more configurable noise models, and writes output DICOMs while preserving all
metadata except PixelData.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pydicom
from pydicom.uid import ExplicitVRLittleEndian
from tqdm import tqdm


LOGGER = logging.getLogger("ct_noise_pipeline")


@dataclass
class NoiseConfig:
    gaussian_enabled: bool = True
    gaussian_mean_hu: float = 0.0
    gaussian_std_hu: float = 15.0
    gaussian_std_range_hu: Optional[Tuple[float, float]] = None
    poisson_enabled: bool = True
    poisson_photon_flux: float = 2.0e5
    poisson_path_length_mm: float = 1.0
    speckle_enabled: bool = False
    speckle_std: float = 0.01
    hu_min: float = -1024.0
    hu_max: float = 3071.0
    noise_scale: float = 1.0


@dataclass
class LowDoseConfig:
    enabled: bool = False
    mu_water_mm_inv: float = 0.02
    path_length_mm: float = 1.0
    full_dose_photons: float = 3.0e5
    dose_ratio: float = 0.25
    electronic_noise_std_counts: float = 2.0


@dataclass
class ProcessingConfig:
    input_dir: Path
    output_dir: Path
    paired_dataset: bool
    batch_size: int
    strict_ct: bool
    overwrite: bool
    seed: Optional[int]
    noise: NoiseConfig
    low_dose: LowDoseConfig


def setup_logging(level: str, log_file: Optional[Path]) -> None:
    """Configure console/file logging."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    handlers: List[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
    )


def discover_input_files(input_dir: Path) -> List[Path]:
    """Collect candidate files recursively and return a stable sorted list."""
    files = [p for p in input_dir.rglob("*") if p.is_file()]
    files.sort()
    return files


def iter_batches(items: Sequence[Path], batch_size: int) -> Iterable[Sequence[Path]]:
    """Yield fixed-size file batches."""
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def resolve_noise_scale(noise_level: str, numeric_scale: Optional[float]) -> float:
    """Resolve final noise scaling from level or explicit numeric override."""
    if numeric_scale is not None:
        if numeric_scale <= 0:
            raise ValueError("noise_scale must be > 0")
        return float(numeric_scale)

    mapping = {"low": 0.6, "medium": 1.0, "high": 1.6}
    return mapping[noise_level]


def hu_to_mu(hu: np.ndarray, mu_water_mm_inv: float) -> np.ndarray:
    """Convert HU to linear attenuation coefficient (1/mm)."""
    return mu_water_mm_inv * (hu / 1000.0 + 1.0)


def mu_to_hu(mu: np.ndarray, mu_water_mm_inv: float) -> np.ndarray:
    """Convert linear attenuation coefficient (1/mm) back to HU."""
    return 1000.0 * (mu / mu_water_mm_inv - 1.0)


def add_gaussian_noise_hu(
    hu: np.ndarray,
    rng: np.random.Generator,
    mean_hu: float,
    std_hu: float,
) -> np.ndarray:
    """Add additive Gaussian noise in HU domain."""
    if std_hu <= 0:
        return hu
    return hu + rng.normal(loc=mean_hu, scale=std_hu, size=hu.shape)


def add_speckle_noise_hu(
    hu: np.ndarray,
    rng: np.random.Generator,
    speckle_std: float,
    mu_water_mm_inv: float = 0.02,
) -> np.ndarray:
    """Add multiplicative speckle noise in attenuation domain."""
    if speckle_std <= 0:
        return hu

    mu = hu_to_mu(hu, mu_water_mm_inv=mu_water_mm_inv)
    mu = np.clip(mu, 1e-8, None)
    noise = rng.normal(loc=0.0, scale=speckle_std, size=hu.shape)
    mu_noisy = np.clip(mu + mu * noise, 1e-8, None)
    return mu_to_hu(mu_noisy, mu_water_mm_inv=mu_water_mm_inv)


def add_poisson_quantum_noise_hu(
    hu: np.ndarray,
    rng: np.random.Generator,
    photon_flux_air: float,
    path_length_mm: float,
    mu_water_mm_inv: float = 0.02,
) -> np.ndarray:
    """Apply Poisson photon noise via Beer-Lambert attenuation model."""
    if photon_flux_air <= 0:
        raise ValueError("photon_flux_air must be > 0")
    if path_length_mm <= 0:
        raise ValueError("path_length_mm must be > 0")

    mu = hu_to_mu(hu, mu_water_mm_inv=mu_water_mm_inv)
    mu = np.clip(mu, 1e-8, None)

    expected_counts = photon_flux_air * np.exp(-mu * path_length_mm)
    expected_counts = np.clip(expected_counts, 1e-6, None)

    noisy_counts = rng.poisson(expected_counts).astype(np.float64)
    noisy_counts = np.clip(noisy_counts, 1.0, None)

    mu_noisy = -np.log(noisy_counts / photon_flux_air) / path_length_mm
    mu_noisy = np.clip(mu_noisy, 1e-8, None)
    return mu_to_hu(mu_noisy, mu_water_mm_inv=mu_water_mm_inv)


def simulate_low_dose_hu(
    hu: np.ndarray,
    rng: np.random.Generator,
    cfg: LowDoseConfig,
    noise_scale: float,
) -> np.ndarray:
    """Approximate low-dose CT using Poisson-Gaussian signal-dependent noise."""
    if cfg.path_length_mm <= 0:
        raise ValueError("low-dose path_length_mm must be > 0")
    if cfg.full_dose_photons <= 0:
        raise ValueError("full_dose_photons must be > 0")
    if cfg.mu_water_mm_inv <= 0:
        raise ValueError("mu_water_mm_inv must be > 0")

    # Higher noise scale => effectively lower dose ratio.
    effective_dose_ratio = np.clip(cfg.dose_ratio / noise_scale, 0.01, 1.0)
    i0_low = cfg.full_dose_photons * effective_dose_ratio

    mu = hu_to_mu(hu, mu_water_mm_inv=cfg.mu_water_mm_inv)
    mu = np.clip(mu, 1e-8, None)

    expected_counts = i0_low * np.exp(-mu * cfg.path_length_mm)
    expected_counts = np.clip(expected_counts, 1e-6, None)
    noisy_counts = rng.poisson(expected_counts).astype(np.float64)

    if cfg.electronic_noise_std_counts > 0:
        noisy_counts += rng.normal(
            loc=0.0,
            scale=cfg.electronic_noise_std_counts,
            size=noisy_counts.shape,
        )

    noisy_counts = np.clip(noisy_counts, 1.0, None)
    mu_noisy = -np.log(noisy_counts / i0_low) / cfg.path_length_mm
    mu_noisy = np.clip(mu_noisy, 1e-8, None)

    return mu_to_hu(mu_noisy, mu_water_mm_inv=cfg.mu_water_mm_inv)


def apply_noise_pipeline(
    hu: np.ndarray,
    rng: np.random.Generator,
    noise_cfg: NoiseConfig,
    low_dose_cfg: LowDoseConfig,
) -> np.ndarray:
    """Apply enabled noise components in a deterministic order."""
    out = hu.astype(np.float32, copy=True)
    scale = noise_cfg.noise_scale

    if low_dose_cfg.enabled:
        out = simulate_low_dose_hu(out, rng=rng, cfg=low_dose_cfg, noise_scale=scale)

    if noise_cfg.poisson_enabled:
        photon_flux = noise_cfg.poisson_photon_flux / scale
        out = add_poisson_quantum_noise_hu(
            out,
            rng=rng,
            photon_flux_air=max(photon_flux, 100.0),
            path_length_mm=noise_cfg.poisson_path_length_mm,
            mu_water_mm_inv=low_dose_cfg.mu_water_mm_inv,
        )

    if noise_cfg.gaussian_enabled:
        if noise_cfg.gaussian_std_range_hu is not None:
            gmin, gmax = noise_cfg.gaussian_std_range_hu
            std = rng.uniform(gmin, gmax) * scale
        else:
            std = noise_cfg.gaussian_std_hu * scale
        out = add_gaussian_noise_hu(
            out,
            rng=rng,
            mean_hu=noise_cfg.gaussian_mean_hu,
            std_hu=std,
        )

    if noise_cfg.speckle_enabled:
        out = add_speckle_noise_hu(
            out,
            rng=rng,
            speckle_std=noise_cfg.speckle_std * scale,
            mu_water_mm_inv=low_dose_cfg.mu_water_mm_inv,
        )

    return np.clip(out, noise_cfg.hu_min, noise_cfg.hu_max)


def get_storable_range(bits_stored: int, pixel_representation: int) -> Tuple[int, int]:
    """Return integer pixel limits encoded by DICOM bit depth/sign."""
    if pixel_representation == 0:
        return 0, (2**bits_stored) - 1
    return -(2 ** (bits_stored - 1)), (2 ** (bits_stored - 1)) - 1


def to_original_pixel_representation(
    hu: np.ndarray,
    slope: float,
    intercept: float,
    bits_stored: int,
    pixel_representation: int,
    target_dtype: np.dtype,
) -> np.ndarray:
    """Convert HU back to stored pixel values preserving source dtype semantics."""
    if slope == 0:
        raise ValueError("RescaleSlope is 0; cannot convert HU back to stored pixels")

    stored = np.rint((hu - intercept) / slope)
    low, high = get_storable_range(bits_stored, pixel_representation)
    stored = np.clip(stored, low, high)
    return stored.astype(target_dtype, copy=False)


def validate_2d_ct_dicom(ds: pydicom.Dataset, strict_ct: bool) -> Tuple[bool, str]:
    """Check if a DICOM dataset can be processed as 2D CT slice."""
    if "PixelData" not in ds:
        return False, "missing PixelData"

    if strict_ct and getattr(ds, "Modality", "").upper() != "CT":
        return False, f"modality={getattr(ds, 'Modality', 'UNKNOWN')}"

    if hasattr(ds, "NumberOfFrames") and int(ds.NumberOfFrames) > 1:
        return False, "multi-frame DICOM not supported by this 2D pipeline"

    return True, ""


def process_one_file(
    src_path: Path,
    noisy_out_path: Path,
    clean_out_path: Optional[Path],
    cfg: ProcessingConfig,
    rng: np.random.Generator,
) -> Tuple[bool, str]:
    """Process one DICOM file. Returns (success, reason)."""
    try:
        ds = pydicom.dcmread(str(src_path), force=False)
    except Exception as exc:  # noqa: BLE001
        return False, f"read_failed: {exc}"

    valid, reason = validate_2d_ct_dicom(ds, strict_ct=cfg.strict_ct)
    if not valid:
        return False, reason

    transfer_syntax = getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", None)
    source_was_compressed = bool(transfer_syntax is not None and transfer_syntax.is_compressed)

    if source_was_compressed:
        # Decode compressed pixel data if a compatible handler is installed.
        try:
            ds.decompress()
        except Exception as exc:  # noqa: BLE001
            return False, f"compressed_decode_failed: {exc}"

    try:
        pixel = ds.pixel_array
    except Exception as exc:  # noqa: BLE001
        return False, f"pixel_decode_failed: {exc}"

    if pixel.ndim != 2:
        return False, f"expected 2D slice, got ndim={pixel.ndim}"

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    if slope == 0:
        return False, "invalid RescaleSlope=0"

    hu = pixel.astype(np.float32) * slope + intercept
    hu_noisy = apply_noise_pipeline(hu, rng=rng, noise_cfg=cfg.noise, low_dose_cfg=cfg.low_dose)

    bits_stored = int(getattr(ds, "BitsStored", getattr(ds, "BitsAllocated", 16)))
    pixel_representation = int(getattr(ds, "PixelRepresentation", 1))
    stored_noisy = to_original_pixel_representation(
        hu_noisy,
        slope=slope,
        intercept=intercept,
        bits_stored=bits_stored,
        pixel_representation=pixel_representation,
        target_dtype=pixel.dtype,
    )

    ds.PixelData = stored_noisy.tobytes()

    # If source was compressed, we now hold uncompressed PixelData bytes.
    # Ensure transfer syntax reflects that before saving.
    if source_was_compressed:
        if not hasattr(ds, "file_meta") or ds.file_meta is None:
            ds.file_meta = pydicom.dataset.FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    noisy_out_path.parent.mkdir(parents=True, exist_ok=True)
    if noisy_out_path.exists() and not cfg.overwrite:
        return False, "output_exists"

    try:
        # Keep original writing behavior while using the non-deprecated API.
        save_kwargs = {"enforce_file_format": False}
        ts_uid = getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", None)
        if ts_uid is not None:
            save_kwargs["implicit_vr"] = bool(ts_uid.is_implicit_VR)
            save_kwargs["little_endian"] = bool(ts_uid.is_little_endian)
        ds.save_as(str(noisy_out_path), **save_kwargs)
    except Exception as exc:  # noqa: BLE001
        return False, f"save_failed: {exc}"

    if clean_out_path is not None:
        clean_out_path.parent.mkdir(parents=True, exist_ok=True)
        if cfg.overwrite or not clean_out_path.exists():
            try:
                shutil.copy2(src_path, clean_out_path)
            except Exception as exc:  # noqa: BLE001
                return False, f"clean_copy_failed: {exc}"

    return True, "ok"


def process_dataset(cfg: ProcessingConfig) -> None:
    """Main batch processor."""
    if not cfg.input_dir.exists():
        raise FileNotFoundError(f"input_dir does not exist: {cfg.input_dir}")
    if not cfg.input_dir.is_dir():
        raise NotADirectoryError(f"input_dir is not a directory: {cfg.input_dir}")

    files = discover_input_files(cfg.input_dir)
    if not files:
        LOGGER.warning("No files found under %s", cfg.input_dir)
        return

    noisy_root = cfg.output_dir / "Input" if cfg.paired_dataset else cfg.output_dir
    clean_root = cfg.output_dir / "GT" if cfg.paired_dataset else None
    noisy_root.mkdir(parents=True, exist_ok=True)
    if clean_root is not None:
        clean_root.mkdir(parents=True, exist_ok=True)

    base_rng = np.random.default_rng(cfg.seed)

    stats = {
        "total": len(files),
        "processed": 0,
        "already_exists": 0,
        "skipped": 0,
        "errors": 0,
    }

    with tqdm(total=len(files), desc="Processing DICOM slices", unit="file") as pbar:
        for batch in iter_batches(files, cfg.batch_size):
            for src_path in batch:
                rel_path = src_path.relative_to(cfg.input_dir)
                noisy_out = noisy_root / rel_path
                clean_out = (clean_root / rel_path) if clean_root is not None else None

                # Fast-path skip when output already exists and overwrite is disabled.
                if noisy_out.exists() and not cfg.overwrite:
                    stats["already_exists"] += 1
                    pbar.update(1)
                    continue

                file_seed = int(base_rng.integers(0, np.iinfo(np.uint32).max, dtype=np.uint32))
                file_rng = np.random.default_rng(file_seed)

                ok, reason = process_one_file(
                    src_path=src_path,
                    noisy_out_path=noisy_out,
                    clean_out_path=clean_out,
                    cfg=cfg,
                    rng=file_rng,
                )

                if ok:
                    stats["processed"] += 1
                else:
                    if reason.startswith("save_failed") or reason.startswith("read_failed"):
                        stats["errors"] += 1
                    elif reason == "output_exists":
                        stats["already_exists"] += 1
                    else:
                        stats["skipped"] += 1
                    if reason != "output_exists":
                        LOGGER.warning("Skipped %s (%s)", src_path, reason)

                pbar.update(1)

    LOGGER.info(
        "Done. total=%d processed=%d already_exists=%d skipped=%d errors=%d",
        stats["total"],
        stats["processed"],
        stats["already_exists"],
        stats["skipped"],
        stats["errors"],
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate synthetic noisy CT DICOM slices from clean HU-calibrated CT data."
    )
    parser.add_argument("--input-dir", required=True, type=Path, help="Input directory with DICOM files.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for generated data.")

    parser.add_argument(
        "--noise-level",
        choices=["low", "medium", "high"],
        default="medium",
        help="Preset noise intensity level.",
    )
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=None,
        help="Numeric noise scale override (>0). Overrides --noise-level.",
    )

    parser.add_argument("--disable-gaussian", action="store_true", help="Disable Gaussian additive noise.")
    parser.add_argument("--gaussian-mean-hu", type=float, default=0.0, help="Gaussian mean (HU).")
    parser.add_argument("--gaussian-std-hu", type=float, default=15.0, help="Gaussian std (HU).")
    parser.add_argument(
        "--gaussian-std-range-hu",
        nargs=2,
        type=float,
        metavar=("MIN", "MAX"),
        default=None,
        help="Per-slice Gaussian std range in HU (e.g. 5 50).",
    )

    parser.add_argument("--disable-poisson", action="store_true", help="Disable Poisson quantum noise.")
    parser.add_argument(
        "--poisson-photon-flux",
        type=float,
        default=2.0e5,
        help="Photon counts in air (before attenuation).",
    )
    parser.add_argument(
        "--poisson-path-length-mm",
        type=float,
        default=1.0,
        help="Effective attenuation path length for Poisson simulation.",
    )

    parser.add_argument("--enable-speckle", action="store_true", help="Enable multiplicative speckle noise.")
    parser.add_argument("--speckle-std", type=float, default=0.01, help="Speckle std in attenuation domain.")

    parser.add_argument("--hu-min", type=float, default=-1024.0, help="Minimum HU clipping value.")
    parser.add_argument("--hu-max", type=float, default=3071.0, help="Maximum HU clipping value.")

    parser.add_argument(
        "--simulate-low-dose",
        action="store_true",
        help="Enable approximate low-dose CT simulation (Poisson-Gaussian attenuation model).",
    )
    parser.add_argument(
        "--lowdose-dose-ratio",
        type=float,
        default=0.25,
        help="Dose fraction relative to full dose (0 < ratio <= 1).",
    )
    parser.add_argument(
        "--lowdose-full-dose-photons",
        type=float,
        default=3.0e5,
        help="Incident photons at full dose.",
    )
    parser.add_argument(
        "--mu-water-mm-inv",
        type=float,
        default=0.02,
        help="Linear attenuation coefficient of water (1/mm).",
    )
    parser.add_argument(
        "--lowdose-path-length-mm",
        type=float,
        default=1.0,
        help="Effective attenuation path length for low-dose approximation.",
    )
    parser.add_argument(
        "--lowdose-electronic-noise-std-counts",
        type=float,
        default=2.0,
        help="Readout noise std in detector counts for low-dose simulation.",
    )

    parser.add_argument("--paired-dataset", action="store_true", help="Write paired layout: GT/ and Input/.")
    parser.add_argument("--batch-size", type=int, default=64, help="Number of files processed per batch.")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed for deterministic output.")
    parser.add_argument(
        "--allow-non-ct",
        action="store_true",
        help="Process non-CT modalities as long as they are 2D DICOM images.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")

    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging verbosity.",
    )
    parser.add_argument("--log-file", type=Path, default=None, help="Optional path to log file.")

    return parser


def parse_args() -> ProcessingConfig:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0")

    if args.gaussian_std_range_hu is not None:
        gmin, gmax = args.gaussian_std_range_hu
        if gmin < 0 or gmax < 0 or gmax < gmin:
            raise ValueError("--gaussian-std-range-hu must satisfy 0 <= min <= max")

    if args.lowdose_dose_ratio <= 0 or args.lowdose_dose_ratio > 1:
        raise ValueError("--lowdose-dose-ratio must be in (0, 1]")

    noise_scale = resolve_noise_scale(args.noise_level, args.noise_scale)

    noise_cfg = NoiseConfig(
        gaussian_enabled=not args.disable_gaussian,
        gaussian_mean_hu=args.gaussian_mean_hu,
        gaussian_std_hu=args.gaussian_std_hu,
        gaussian_std_range_hu=tuple(args.gaussian_std_range_hu)
        if args.gaussian_std_range_hu is not None
        else None,
        poisson_enabled=not args.disable_poisson,
        poisson_photon_flux=args.poisson_photon_flux,
        poisson_path_length_mm=args.poisson_path_length_mm,
        speckle_enabled=args.enable_speckle,
        speckle_std=args.speckle_std,
        hu_min=args.hu_min,
        hu_max=args.hu_max,
        noise_scale=noise_scale,
    )

    low_dose_cfg = LowDoseConfig(
        enabled=args.simulate_low_dose,
        mu_water_mm_inv=args.mu_water_mm_inv,
        path_length_mm=args.lowdose_path_length_mm,
        full_dose_photons=args.lowdose_full_dose_photons,
        dose_ratio=args.lowdose_dose_ratio,
        electronic_noise_std_counts=args.lowdose_electronic_noise_std_counts,
    )

    setup_logging(args.log_level, args.log_file)

    return ProcessingConfig(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        paired_dataset=args.paired_dataset,
        batch_size=args.batch_size,
        strict_ct=not args.allow_non_ct,
        overwrite=args.overwrite,
        seed=args.seed,
        noise=noise_cfg,
        low_dose=low_dose_cfg,
    )


def main() -> None:
    cfg = parse_args()
    process_dataset(cfg)


if __name__ == "__main__":
    main()
