import io

import numpy as np
import pytest
from rasterio.io import MemoryFile

from app.uploads import tiff_to_npy_bytes


def _tiff_bytes(image):
    with MemoryFile() as memory_file:
        with memory_file.open(
            driver="GTiff",
            height=image.shape[1],
            width=image.shape[2],
            count=image.shape[0],
            dtype=image.dtype,
        ) as dataset:
            dataset.write(image)
        return memory_file.read()


def test_tiff_to_npy_bytes_creates_loadable_numpy_file():
    image = np.arange(13 * 64 * 64, dtype=np.uint16).reshape(13, 64, 64)

    converted = tiff_to_npy_bytes(_tiff_bytes(image))

    assert converted.startswith(b"\x93NUMPY")
    np.testing.assert_array_equal(
        np.load(io.BytesIO(converted), allow_pickle=False),
        image,
    )


def test_tiff_to_npy_bytes_rejects_invalid_tiff():
    with pytest.raises(ValueError, match="Could not read"):
        tiff_to_npy_bytes(b"not a TIFF")
