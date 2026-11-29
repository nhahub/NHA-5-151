# EuroSAT-MS Prediction API

The API and UI use the existing `SmallCNN` trained for 13-channel EuroSAT-MS.
They do not accept or convert RGB images. The trained checkpoint is not
included in this repository; without it the API starts in an unavailable state
and `/predict` returns HTTP 503. It never predicts with randomly initialized
weights.

## Checkpoint configuration

Set `EUROSAT_MS_CHECKPOINT_PATH` to the real training checkpoint before
starting the API. The checkpoint must use the training save format and contain
`model_state_dict`, `model_name` (`SmallCNN`), `num_channels` (`13`), and
`classes`. The model architecture and class names are loaded from this
checkpoint metadata.

```powershell
$env:EUROSAT_MS_CHECKPOINT_PATH = "C:\path\to\best_model.pth"
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

If the variable is unset or points to a missing file, the server remains
available, `/health` reports `model_loaded: false`, and `/predict` returns
503. An invalid or incompatible checkpoint fails startup rather than serving
predictions.

## Input and preprocessing contract

`POST /predict` accepts `image_base64`, containing standard base64 of a binary
NumPy `.npy` file, plus an explicit `layout` field. The decoded array must be
a single real numeric array; `.npz`, JPEG, PNG, and RGB inputs are rejected.

Accepted shapes are exactly `(13, 64, 64)` for `CHW` or `(64, 64, 13)` for
`HWC`. `layout` defaults to `CHW`. The API rejects invalid base64, other
channel counts, spatial sizes, non-finite values, and negative values with
HTTP 422. It does not resize or apply mean/std normalization.

Example request (replace the placeholder with the base64 encoding of a real
`.npy` file):

```json
{
  "image_base64": "<base64-encoded .npy bytes>",
  "layout": "CHW"
}
```

After layout conversion, the API calls
`src.dataset_ms.preprocess_multispectral_array`, which applies the existing
training transforms: cast to float32, reject negative/non-finite values,
divide by 10000 when the maximum exceeds 1, clip to `[0, 1]`, and return CHW.
The established dataset training path remains unchanged. The API does not
infer or reorder band identities. Inputs must use the same channel order as
the data used to train the checkpoint. The physical TIFF band order is not
verified by this repository's current local data.

## Endpoints

- `GET /health`: API status and whether a compatible checkpoint was loaded.
- `POST /predict`: validates the input, runs the model under `torch.no_grad()`,
  applies softmax, and returns predicted class, confidence, a low-confidence
  flag, and probabilities for every checkpoint class.
- `GET /monitor/status`: thresholds, alerts, and the latest 100 prediction
  records.
- `GET /docs`: FastAPI-generated OpenAPI documentation.

## Monitoring

Each successful prediction is appended to JSONL with UTC timestamp, predicted
class, and confidence. The in-memory monitor restores and exposes the latest
100 valid records from that log on startup.

Configuration:

| Environment variable | Default | Meaning |
| --- | ---: | --- |
| `EUROSAT_MS_PREDICTION_LOG_PATH` | `outputs/predictions.jsonl` | JSONL log location |
| `EUROSAT_MS_LOW_CONFIDENCE_THRESHOLD` | `0.6` | Predictions below this confidence are flagged |
| `EUROSAT_MS_LOW_CONFIDENCE_RATE_THRESHOLD` | `0.2` | Alert when at least this fraction of the window is low-confidence |
| `EUROSAT_MS_DOMINANCE_THRESHOLD` | `0.8` | Alert when one class reaches this fraction of the window |

These are initial monitoring values and require calibration on real deployment
traffic. The dominance alert is only a signal for review, not a model-quality
conclusion.

## Streamlit UI

The UI accepts `.npy` arrays in CHW or HWC layout, sends their base64-encoded
file bytes to the API, displays predicted class, confidence, class
probabilities, and current monitoring alerts. It shows a clear
unavailable-checkpoint state.

```powershell
streamlit run app/streamlit_app.py
```

Set `EUROSAT_MS_API_URL` to override the default API URL
`http://127.0.0.1:8000`.
