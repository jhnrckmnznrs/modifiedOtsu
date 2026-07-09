import numpy as np
import pytest

pytest.importorskip("tifffile")
import tifffile

from modifiedOtsu.runner import main


def test_cli_recursive_preserves_subdirectories(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    (dataset / "ALN").mkdir(parents=True)
    (dataset / "ELD").mkdir(parents=True)

    tifffile.imwrite(dataset / "ALN" / "a.tif", np.zeros((1, 5, 5), dtype=np.uint8))
    tifffile.imwrite(dataset / "ELD" / "e.tif", np.zeros((1, 5, 5), dtype=np.uint8))

    output = tmp_path / "results"

    monkeypatch.setattr(
        "sys.argv",
        [
            "modified-otsu",
            "--input",
            str(dataset),
            "--output-dir",
            str(output),
            "--recursive",
            "--window",
            "1",
            "3",
            "3",
            "--delta",
            "0",
        ],
    )

    main()

    assert (output / "ALN" / "a.tif").exists()
    assert (output / "ELD" / "e.tif").exists()

    mask = tifffile.imread(output / "ALN" / "a.tif")
    assert mask.shape == (1, 5, 5)
    assert mask.dtype == np.uint8
