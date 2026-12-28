from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIRECTORY = PROJECT_ROOT / "models" / "v1_archive"

metadata_path = MODEL_DIRECTORY / "metadata.json"
metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

features = metadata["features"]
X = pd.DataFrame([[0.0] * len(features)], columns=features)

model_files = [
    "lightgbm_q10.pkl",
    "lightgbm_q50.pkl",
    "lightgbm_q90.pkl",
    "lightgbm_regression.pkl",
    "xgboost_regression.pkl",
]

for filename in model_files:
    model_path = MODEL_DIRECTORY / filename
    model = joblib.load(model_path)

    prediction = np.asarray(model.predict(X)).reshape(-1)

    assert len(prediction) == 1
    assert np.isfinite(prediction).all()

    print(f"{filename}: prediction successful ({prediction[0]:.6f})")

print("\nAll five V1 models passed the prediction smoke test.")
