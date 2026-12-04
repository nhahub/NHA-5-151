from io import BytesIO

import numpy as np
from rasterio.io import MemoryFile


def tiff_to_npy_bytes(data):
    try:
        with MemoryFile(data) as memory_file:
            with memory_file.open() as dataset:
                image = dataset.read()
    except (OSError, ValueError) as exc:
        raise ValueError("Could not read the uploaded GeoTIFF.") from exc

    output = BytesIO()
    np.save(output, image, allow_pickle=False)
    return output.getvalue()
