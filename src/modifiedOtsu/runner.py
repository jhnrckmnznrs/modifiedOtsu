"""Command-line interface for modifiedOtsu."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable

import numpy as np

from modifiedOtsu import getMask


TIFF_EXTENSIONS = {".tif", ".tiff"}
SUPPORTED_EXTENSIONS = TIFF_EXTENSIONS | {".npy"}


def _is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def _iter_inputs(input_path: Path, recursive: bool) -> list[Path]:
    if input_path.is_file():
        if not _is_supported(input_path):
            raise ValueError(f"Unsupported input extension: {input_path}")
        return [input_path]

    if not input_path.is_dir():
        raise ValueError(f"Input is neither a file nor a directory: {input_path}")

    iterator: Iterable[Path]
    iterator = input_path.rglob("*") if recursive else input_path.iterdir()

    files = [path for path in iterator if path.is_file() and _is_supported(path)]
    return sorted(files, key=lambda path: str(path).lower())


def _load_image(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        image = np.load(path)
    elif path.suffix.lower() in TIFF_EXTENSIONS:
        try:
            import tifffile
        except ImportError as error:
            raise ImportError(
                "tifffile is required to read TIFF files. Install with: "
                "python -m pip install modifiedOtsu[tiff]"
            ) from error

        image = tifffile.imread(path)
    else:
        raise ValueError(f"Unsupported input extension: {path}")

    if image.ndim != 3:
        raise ValueError(f"Expected a 3D image/movie, got shape {image.shape}: {path}")

    if not np.issubdtype(image.dtype, np.integer):
        raise ValueError(f"Expected integer image dtype, got {image.dtype}: {path}")

    return np.ascontiguousarray(image)


def _default_output_dir(input_path: Path) -> Path:
    if input_path.is_dir():
        return input_path / "modified_otsu"

    parent = input_path.parent if input_path.parent != Path("") else Path(".")
    return parent / f"{input_path.stem}_modified_otsu"


def _output_mask_path(input_root: Path, output_root: Path, input_file: Path) -> Path:
    if input_root.is_file():
        relative_parent = Path("")
    else:
        relative_parent = input_file.relative_to(input_root).parent

    if input_file.suffix.lower() in TIFF_EXTENSIONS:
        filename = input_file.name
    else:
        filename = f"{input_file.stem}.tif"

    return output_root / relative_parent / filename


def _threshold_path(mask_path: Path) -> Path:
    return mask_path.with_name(f"{mask_path.stem}_threshold.tif")


def _save_tiff(path: Path, array: np.ndarray) -> None:
    try:
        import tifffile
    except ImportError as error:
        raise ImportError(
            "tifffile is required to save TIFF files. Install with: "
            "python -m pip install modifiedOtsu[tiff]"
        ) from error

    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, array)


def _process_one(
    input_root: Path,
    output_root: Path,
    input_file: Path,
    window_size: tuple[int, int, int],
    delta: float,
    save_thresholds: bool,
) -> Path:
    image = _load_image(input_file)
    threshold_map, binary_mask = getMask(image, window_size=window_size, delta=delta)

    mask_path = _output_mask_path(input_root, output_root, input_file)
    _save_tiff(mask_path, binary_mask.astype(np.uint8) * 255)

    if save_thresholds:
        _save_tiff(_threshold_path(mask_path), threshold_map.astype(np.uint16))

    return mask_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Park-style local modified Otsu thresholding."
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        type=Path,
        help="Input .npy/.tif/.tiff file or directory.",
    )
    parser.add_argument(
        "--output",
        "--output-dir",
        "-o",
        type=Path,
        default=None,
        help="Output directory. If omitted, a safe directory is created.",
    )
    parser.add_argument(
        "--window",
        type=int,
        nargs=3,
        default=(3, 3, 3),
        metavar=("Z_OR_T", "Y", "X"),
        help=(
            "Local window size as z/t y x. Default: 3 3 3. "
            "Use 1 s s for the exact Park 2D+time local-window form."
        ),
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=0.2,
        help="Relative class-mean contrast cutoff. Use 0 for local Otsu.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Process input directories recursively and preserve subdirectories.",
    )
    parser.add_argument(
        "--save-thresholds",
        action="store_true",
        help="Also save threshold maps as *_threshold.tif.",
    )

    args = parser.parse_args()

    input_path = args.input.expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input does not exist: {input_path}")

    output_root = (
        args.output.expanduser().resolve()
        if args.output is not None
        else _default_output_dir(input_path).resolve()
    )

    files = _iter_inputs(input_path, recursive=args.recursive)

    if not files:
        raise ValueError(f"No supported input files found: {input_path}")

    output_root.mkdir(parents=True, exist_ok=True)

    for index, input_file in enumerate(files, start=1):
        print(f"[{index}/{len(files)}] {input_file}")
        output_file = _process_one(
            input_root=input_path,
            output_root=output_root,
            input_file=input_file,
            window_size=tuple(args.window),
            delta=args.delta,
            save_thresholds=args.save_thresholds,
        )
        print(f"    -> {output_file}")

    print(f"Done. Results are in {output_root}")


if __name__ == "__main__":
    main()
