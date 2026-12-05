import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import joblib
import holidays

from pathlib import Path
from xgboost import XGBRegressor


BASE_DIR = Path(__file__).resolve().parent

LOCATIONS = [
    (55.6761, 12.5683),
    (55.6419, 12.0878),
    (54.77, 11.45)
]

config = joblib.load(
    BASE_DIR / "preprocessing_config.joblib"
)


class DemandLSTM(nn.Module):

    def __init__(self, input_size, hidden_size=64):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        return self.fc(output[:, -1, :])


def fetch_weather(latitude, longitude, origin, target):

    historical_url = (
        "https://previous-runs-api.open-meteo.com/v1/forecast"
    )

    forecast_url = (
        "https://api.open-meteo.com/v1/forecast"
    )

    common_params = {
        "latitude": latitude,
        "longitude": longitude,
        "models": "ecmwf_ifs025",
        "timezone": "GMT",
        "wind_speed_unit": "ms"
    }

    historical_params = {
        **common_params,
        "hourly": (
            "temperature_2m_previous_day2,"
            "wind_speed_10m_previous_day2"
        ),
        "past_days": 7,
        "forecast_days": 1
    }

    forecast_params = {
        **common_params,
        "hourly": "temperature_2m,wind_speed_10m",
        "forecast_days": 4
    }

    historical_response = requests.get(
        historical_url,
        params=historical_params,
        timeout=60
    )

    historical_response.raise_for_status()

    historical = pd.DataFrame(
        historical_response.json()["hourly"]
    )

    historical = historical.rename(columns={
        "temperature_2m_previous_day2": "temperature",
        "wind_speed_10m_previous_day2": "wind_speed"
    })

    forecast_response = requests.get(
        forecast_url,
        params=forecast_params,
        timeout=60
    )

    forecast_response.raise_for_status()

    forecast = pd.DataFrame(
        forecast_response.json()["hourly"]
    )

    forecast = forecast.rename(columns={
        "temperature_2m": "temperature",
        "wind_speed_10m": "wind_speed"
    })

    for frame in [historical, forecast]:

        frame["time"] = pd.to_datetime(
            frame["time"], utc=True
        )

        frame.set_index("time", inplace=True)

    combined = pd.concat([
        historical.loc[historical.index <= origin],
        forecast.loc[forecast.index > origin]
    ]).sort_index()

    return combined



def build_features(origin, target):

    regional_weather = []

    for latitude, longitude in LOCATIONS:

        weather = fetch_weather(
            latitude, longitude, origin, target
        )

        regional_weather.append(weather)

    required_index = pd.date_range(
        end=target,
        periods=config["lookback"],
        freq="h"
    )

    regional_weather = [
        frame.reindex(required_index)
        for frame in regional_weather
    ]

    for frame in regional_weather:
        if frame.isna().any().any():
            raise ValueError(
                "Missing hourly weather forecasts."
            )

    df = pd.DataFrame(index=required_index)

    df["mean_temperature"] = np.mean([
        frame["temperature"].to_numpy()
        for frame in regional_weather
    ], axis=0)

    df["mean_wind_speed"] = np.mean([
        frame["wind_speed"].to_numpy()
        for frame in regional_weather
    ], axis=0)

    df["heating_degree"] = np.maximum(
        0, 18 - df["mean_temperature"]
    )

    local_time = df.index.tz_convert(
        "Europe/Copenhagen"
    )

    df["hour"] = local_time.hour
    df["day_of_week"] = local_time.dayofweek
    df["month"] = local_time.month
    df["day"] = local_time.day

    df["is_weekend"] = (
        local_time.dayofweek >= 5
    ).astype(int)

    dk_holidays = holidays.Denmark(
        years=local_time.year.unique().tolist()
    )

    df["is_holiday"] = [
        int(date in dk_holidays)
        for date in local_time.date
    ]

    df["is_christmas_period"] = (
        (df["month"] == 12) &
        (df["day"] >= 15)
    ).astype(int)

    for feature, period in [
        ("hour", 24),
        ("day_of_week", 7),
        ("month", 12)
    ]:

        df[f"{feature}_sin"] = np.sin(
            2 * np.pi * df[feature] / period
        )

        df[f"{feature}_cos"] = np.cos(
            2 * np.pi * df[feature] / period
        )

    return df


def create_tabular_features(X):

    features = [X[:, -1, :]]

    for window in [6, 12, 24, 48, 168]:

        weather_window = X[:, -window:, :3]

        features.extend([
            weather_window.mean(axis=1),
            weather_window.std(axis=1),
            weather_window.min(axis=1),
            weather_window.max(axis=1)
        ])

    return np.concatenate(features, axis=1)



def generate_forecast():

    origin = pd.Timestamp.now(tz="UTC").floor("h")

    target = origin + pd.Timedelta(
        hours=config["horizon"]
    )

    df = build_features(origin, target)

    X_scaled = config["feature_scaler"].transform(
        df[config["feature_columns"]]
    )

    X = X_scaled.astype(np.float32)[None, :, :]

    # XGBoost prediction

    xgb_model = XGBRegressor()

    xgb_model.load_model(
        BASE_DIR / "models/xgboost_model.json"
    )

    X_tab = create_tabular_features(X)

    xgb_scaled = xgb_model.predict(X_tab)

    xgb_pred = config["target_scaler"].inverse_transform(
        xgb_scaled.reshape(-1, 1)
    )[0, 0]

    # LSTM prediction

    lstm_model = DemandLSTM(
        input_size=len(config["feature_columns"])
    )

    lstm_model.load_state_dict(
        torch.load(
            BASE_DIR / "models/lstm_model.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    lstm_model.eval()

    with torch.no_grad():

        lstm_scaled = lstm_model(
            torch.from_numpy(X)
        ).numpy()

    lstm_pred = config["target_scaler"].inverse_transform(
        lstm_scaled
    )[0, 0]

    # Apply the validation-based correction factors

        # Apply validation-based multiplicative bias correction

    xgb_corrected = float(
        xgb_pred * config["alpha_xgb"]
    )

    lstm_corrected = float(
        lstm_pred * config["alpha_lstm"]
    )

    # Weighted ensemble

    w = config["ensemble_weight"]

    ensemble = (
        w * xgb_corrected
        + (1 - w) * lstm_corrected
    )

    # Local forecast target

    local_target = target.tz_convert("Europe/Copenhagen")

    hour = local_target.hour
    month = local_target.month

    # Validation-based hour-aware ensemble

    hour_aware_ensemble = ensemble

    peak_start, peak_end = config["peak_hours"]

    if peak_start <= hour < peak_end:

        hour_aware_ensemble *= (
            1 + config["hour_aware_beta"]
        )

    # Experimental seasonal ensemble

    seasonal_ensemble = ensemble
    seasonal_factor = 1.0

    summer = month in config["summer_months"]

    night_start, night_end = config["night_hours"]

    if summer:

        if peak_start <= hour < peak_end:

            seasonal_factor = config["summer_peak_factor"]

        elif night_start <= hour < night_end:

            seasonal_factor = config["summer_night_factor"]

    seasonal_ensemble *= seasonal_factor

    if month in [12, 1, 2]:

        season = "Winter"

    elif month in [3, 4, 5]:

        season = "Spring"

    elif month in [6, 7, 8]:

        season = "Summer"

    else:

        season = "Autumn"

    return {
        "origin": origin.tz_convert("Europe/Copenhagen"),
        "target": local_target,

        "xgboost": xgb_corrected,
        "lstm": lstm_corrected,

        "ensemble": float(ensemble),

        "hour_aware_ensemble": float(
            hour_aware_ensemble
        ),

        "seasonal_ensemble": float(
            seasonal_ensemble
        ),

        "ensemble_weight": float(w),

        "seasonal_factor": float(seasonal_factor),

        "season": season,

        "temperature": float(
            df["mean_temperature"].iloc[-1]
        ),

        "wind_speed": float(
            df["mean_wind_speed"].iloc[-1]
        ),

        "is_holiday": bool(
            df["is_holiday"].iloc[-1]
        ),

        "is_weekend": bool(
            df["is_weekend"].iloc[-1]
        )
    }