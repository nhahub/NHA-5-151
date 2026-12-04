import base64
import binascii
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from src.dataset_ms import preprocess_multispectral_array
from src.model import SmallCNN


CHANNELS = 13
IMAGE_HEIGHT = 64
IMAGE_WIDTH = 64


@dataclass(frozen=True)
class InferenceResult:
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]


class ModelContractError(ValueError):
    """Raised when a checkpoint does not match the trained MS model contract."""


def decode_multispectral_upload(image_base64, layout):
    try:
        encoded_image = base64.b64decode(image_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("image_base64 must contain valid base64.") from exc

    if encoded_image.startswith(b"\x93NUMPY"):
        try:
            image = np.load(BytesIO(encoded_image), allow_pickle=False)
        except (EOFError, OSError, ValueError) as exc:
            raise ValueError(
                "image_base64 does not contain a valid .npy array."
            ) from exc

        if not isinstance(image, np.ndarray):
            raise ValueError("The .npy file must contain one numeric array.")
        if image.dtype.kind not in "iuf":
            raise ValueError("The .npy array must contain real numeric values.")

        if layout == "CHW":
            expected_shape = (CHANNELS, IMAGE_HEIGHT, IMAGE_WIDTH)
            if image.shape != expected_shape:
                raise ValueError(
                    f"Expected a CHW 13-band array with shape {expected_shape}; "
                    f"got {image.shape}."
                )
        elif layout == "HWC":
            expected_shape = (IMAGE_HEIGHT, IMAGE_WIDTH, CHANNELS)
            if image.shape != expected_shape:
                raise ValueError(
                    f"Expected an HWC 13-band array with shape {expected_shape}; "
                    f"got {image.shape}."
                )
            image = np.transpose(image, (2, 0, 1))
        else:
            raise ValueError("layout must be either CHW or HWC.")
    else:
        from rasterio.io import MemoryFile

        try:
            with MemoryFile(encoded_image) as memory_file:
                with memory_file.open() as dataset:
                    image = dataset.read()
        except (OSError, ValueError) as exc:
            raise ValueError(
                "image_base64 must encode a valid 13-band GeoTIFF or .npy file."
            ) from exc

        if image.dtype.kind not in "iuf":
            raise ValueError("The TIFF must contain real numeric values.")
        expected_shape = (CHANNELS, IMAGE_HEIGHT, IMAGE_WIDTH)
        if image.shape != expected_shape:
            raise ValueError(
                f"Expected a 13-band TIFF with shape {expected_shape}; "
                f"got {image.shape}."
            )

    return image


class ModelPredictor:
    def __init__(self, model, classes):
        self.model = model
        self.classes = list(classes)
        self.model.eval()

    def predict(self, image_chw):
        image_tensor = preprocess_multispectral_array(
            image_chw,
            num_channels=CHANNELS,
        )

        with torch.no_grad():
            logits = self.model(image_tensor.unsqueeze(0))
            if logits.ndim != 2 or logits.shape[1] != len(self.classes):
                raise RuntimeError(
                    "Model output does not match the checkpoint class list."
                )
            if not torch.isfinite(logits).all():
                raise RuntimeError("Model produced non-finite logits.")
            probabilities_tensor = torch.softmax(logits, dim=1)[0]

        probabilities = {
            class_name: float(probabilities_tensor[index].item())
            for index, class_name in enumerate(self.classes)
        }
        predicted_index = int(torch.argmax(probabilities_tensor).item())

        return InferenceResult(
            predicted_class=self.classes[predicted_index],
            confidence=probabilities[self.classes[predicted_index]],
            probabilities=probabilities,
        )


def load_predictor(checkpoint_path):
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        try:
            checkpoint = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            )
        except TypeError:
            checkpoint = torch.load(path, map_location="cpu")
    except Exception as exc:
        raise ModelContractError(
            f"Could not read the checkpoint: {exc}"
        ) from exc

    if not isinstance(checkpoint, dict):
        raise ModelContractError("Checkpoint must contain a metadata dictionary.")

    model_name = checkpoint.get("model_name")
    if model_name != "SmallCNN":
        raise ModelContractError(
            f"Expected a SmallCNN checkpoint, got {model_name!r}."
        )

    num_channels = checkpoint.get("num_channels")
    if num_channels != CHANNELS:
        raise ModelContractError(
            f"Expected a {CHANNELS}-channel checkpoint, got {num_channels!r}."
        )

    classes = checkpoint.get("classes")
    if isinstance(classes, dict):
        try:
            classes = [
                classes[key]
                for key in sorted(classes, key=lambda key: int(key))
            ]
        except (KeyError, TypeError, ValueError):
            classes = None
    elif isinstance(classes, (list, tuple)):
        classes = list(classes)
    else:
        classes = None

    if (
        not isinstance(classes, list)
        or not classes
        or any(not isinstance(name, str) or not name for name in classes)
        or len(set(classes)) != len(classes)
    ):
        raise ModelContractError(
            "Checkpoint must contain a non-empty, unique class-name list."
        )

    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ModelContractError(
            "Checkpoint does not contain model_state_dict."
        )

    model = SmallCNN(num_classes=len(classes), in_channels=CHANNELS)
    try:
        model.load_state_dict(state_dict)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ModelContractError(
            f"Checkpoint model weights do not match the model contract: {exc}"
        ) from exc
    model.eval()
    return ModelPredictor(model, classes)
