import json
import logging
import sys
from datetime import datetime, timezone

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field


# Load the current Stage 4 champion model (v2).
model = joblib.load("models/model.joblib")

# Features must match the training model's expected order.
FEATURE_COLUMNS = [
    "pm25_today",
    "wind_kmph",
    "humidity_pct",
    "temp_c",
    "traffic_index",
    "stubble_fires",
    "day_type",
    "station_zone",
]


# JSON logging configuration.
class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
        }

        if hasattr(record, "data"):
            log_data.update(record.data)

        return json.dumps(log_data)


logger = logging.getLogger("prediction_api")
logger.setLevel(logging.INFO)
logger.propagate = False

handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JSONFormatter())

if not logger.handlers:
    logger.addHandler(handler)


# Request schema with automatic validation.
class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pm25_today: float = Field(..., le=550)
    wind_kmph: float
    humidity_pct: float
    temp_c: float = Field(..., ge=2.5)
    traffic_index: float
    stubble_fires: float
    day_type: str
    station_zone: str


app = FastAPI(title="MP128 Air Quality Prediction API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest):
    input_data = request.model_dump()

    # Preserve the exact feature order expected by the trained model.
    input_df = pd.DataFrame(
        [[input_data[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
    )

    prediction = float(model.predict(input_df)[0])

    # One JSON log line per successful prediction.
    logger.info(
        "Prediction generated",
        extra={
            "data": {
                "prediction": prediction,
                "features": input_data,
            }
        },
    )

    return {"prediction": prediction}
