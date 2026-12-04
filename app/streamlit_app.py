import base64
import io
import json
import os
import urllib.error
import urllib.request

import numpy as np
import streamlit as st

from app.uploads import tiff_to_npy_bytes


DEFAULT_API_URL = os.getenv(
    "EUROSAT_MS_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")


def _request_json(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="GET" if data is None else "POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def _valid_shape(image, layout):
    if layout == "CHW":
        return image.shape == (13, 64, 64)
    return image.shape == (64, 64, 13)


def _validate_array(image, layout):
    if not isinstance(image, np.ndarray):
        raise ValueError("Upload a single NumPy array, not an archive.")
    if image.dtype.kind not in "iuf":
        raise ValueError("The array must contain numeric values.")
    if not _valid_shape(image, layout):
        expected = "(13, 64, 64)" if layout == "CHW" else "(64, 64, 13)"
        raise ValueError(f"Expected {layout} shape {expected}.")
    if not np.isfinite(image).all():
        raise ValueError("The array contains NaN or infinite values.")
    if image.min() < 0:
        raise ValueError("The array contains negative values.")


def _show_monitoring(api_url):
    try:
        status = _request_json(f"{api_url}/monitor/status")
        st.caption(
            f"Monitoring window: {status['predictions_in_window']}/"
            f"{status['window_size']} predictions"
        )
        if status["alerts"]:
            for alert in status["alerts"]:
                st.warning(f"{alert['code']}: {alert['message']}")
        else:
            st.success("No active monitoring alerts.")
    except (
        urllib.error.URLError,
        TimeoutError,
        json.JSONDecodeError,
        KeyError,
    ) as exc:
        st.error(f"Cannot load monitoring status: {exc}")


st.set_page_config(page_title="EuroSAT-MS Predictor")
st.title("EuroSAT-MS Multispectral Prediction")
st.caption(
    "Upload a 13-band GeoTIFF to convert it to NumPy .npy automatically, "
    "or upload an existing .npy array. RGB images are not supported."
)

api_url = st.text_input("Prediction API URL", value=DEFAULT_API_URL).rstrip("/")
model_available = False
try:
    health = _request_json(f"{api_url}/health")
    model_available = bool(health.get("model_loaded"))
    if model_available:
        st.success("The 13-band model is available.")
    else:
        st.error(
            "Checkpoint unavailable. The API is running, but predictions "
            "cannot be made until its checkpoint is configured."
        )
        if health.get("detail"):
            st.caption(health["detail"])
except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
    st.error(f"Cannot reach the prediction API: {exc}")

_show_monitoring(api_url)

uploaded = st.file_uploader(
    "Upload a 13-band GeoTIFF or .npy file",
    type=("tif", "tiff", "npy"),
)
layout = (
    st.selectbox("Array layout", options=("CHW", "HWC"))
    if uploaded is not None and uploaded.name.lower().endswith(".npy")
    else "CHW"
)

if st.button("Predict", disabled=not model_available or uploaded is None) and (
    uploaded is not None
):
    try:
        uploaded_bytes = uploaded.getvalue()
        if uploaded.name.lower().endswith((".tif", ".tiff")):
            uploaded_bytes = tiff_to_npy_bytes(uploaded_bytes)
            image = np.load(io.BytesIO(uploaded_bytes), allow_pickle=False)
            layout = "CHW"
            _validate_array(image, layout)
            st.info("GeoTIFF converted to NumPy .npy for prediction.")
        else:
            image = np.load(io.BytesIO(uploaded_bytes), allow_pickle=False)
            _validate_array(image, layout)

        result = _request_json(
            f"{api_url}/predict",
            {
                "image_base64": base64.b64encode(
                    uploaded_bytes
                ).decode("ascii"),
                "layout": layout,
            },
        )
        st.subheader(result["predicted_class"])
        st.metric("Confidence", f"{result['confidence']:.1%}")
        st.bar_chart(
            {
                "class": list(result["probabilities"]),
                "probability": list(result["probabilities"].values()),
            },
            x="class",
            y="probability",
            horizontal=True,
        )
        _show_monitoring(api_url)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        st.error(f"Prediction request failed ({exc.code}): {detail}")
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        st.error(f"Could not process the uploaded input: {exc}")
