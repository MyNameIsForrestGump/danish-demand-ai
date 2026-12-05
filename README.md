# Danish Demand AI

**48-hour-ahead electricity demand forecasting for Eastern Denmark (DK2)**

Developed by Marinescu Mihnea-Ionut.

## Project overview

The goal of this project is to forecast hourly electricity consumption in Eastern Denmark 48 hours in advance using weather forecasts, calendar information, machine learning and deep learning. The project explores whether electricity demand can be predicted accurately without relying on recently measured consumption, which may not yet be available when a forecast is generated.

The project also includes a Streamlit dashboard that generates live forecasts and visualizes historical model performance.

## Dataset and feature engineering

The dataset contains 23,838 consecutive hourly observations, covering March 7, 2024 to November 25, 2026 (UTC), with no missing values or duplicate timestamps after preprocessing.

- **Electricity demand:** Energinet Energy Data Service, Production and Consumption – Settlement dataset, DK2 bidding zone. The target is hourly gross electricity consumption in MWh.
- **Weather:** Open-Meteo historical forecasts for Copenhagen, Roskilde and Lolland, using the ECMWF model and the `previous_day2` forecast variables.
- **Calendar:** Local hour, day of the week, month, weekends, Danish public holidays and the Christmas period.

Regional mean temperature, wind speed and a heating-demand indicator, `max(0, 18 - temperature)`, were constructed. Cyclical sine and cosine encodings represent hour, weekday and month. The models use 168-hour sequences of weather and calendar features ending at the forecast target, without using future measured consumption.

The data were split chronologically into training (70%), validation (15%) and test (15%) periods, with forecast-origin constraints at evaluation boundaries. Standardization parameters were fitted on training data only.

## Model selection

Two complementary approaches were selected:

- **XGBoost:** A gradient-boosted decision tree model that captures nonlinear relationships and interactions between weather, calendar variables and aggregated weather statistics. It provides a strong baseline for structured tabular data.
- **LSTM (Long Short-Term Memory):** A recurrent neural network designed to learn temporal dependencies. It processes 168-hour sequences with 12 input features, uses 64 hidden units and a small fully connected prediction head. Training uses mean squared error, Adam and validation-based early stopping.

A historical average based on the hour and day of the week was used as a simple reference baseline. All models were evaluated using MAE, RMSE, MAPE, bias and R².

## From individual models to an ensemble

The initial models captured the daily demand patterns but systematically underestimated consumption on the test period. To address this, a separate multiplicative correction factor was estimated for each model using validation predictions only:

```math
\alpha^* = \frac{\sum_i y_i\hat{y}_i}{\sum_i\hat{y}_i^2}
```

The corrected prediction is `alpha * prediction`. For example, the XGBoost correction increased its predictions by 8.57%. This is a statistical calibration factor, not a direct estimate of electricity demand growth.

Because the corrected XGBoost and LSTM models achieved similar accuracy, a weighted ensemble was introduced to combine their complementary predictions:

```math
\hat{y}_E = w\hat{y}_{XGB,c} + (1-w)\hat{y}_{LSTM,c}
```

The weight `w` is constrained to [0, 1] and estimated by minimizing squared error on the validation set. A further validation-based peak-hour correction produced the Hour-Aware Ensemble.

## Seasonal hour-aware adjustments

While inspecting the predictions for a week in July, we noticed that the ensemble still underestimated several daytime peaks and overestimated some nighttime minima. This motivated two additional experimental adjustments to the weighted ensemble:

- **Peak hours (12:00–18:00):** increase predicted demand by 7%.
- **Night hours (02:00–05:00):** decrease predicted demand by 3.5%.

The adjusted curves looked closer to actual demand during the selected July week. However, applying these corrections throughout the entire test period worsened overall accuracy, especially in October and November. Monthly evaluation showed that their benefit was not consistent across the summer either: the combined correction performed best among the compared ensemble variants in August, while the validation-based Hour-Aware Ensemble performed better in July.

This observation motivated the **Seasonal Hour-Aware Ensemble**, a simple rule-based variant that applies the manual adjustments only during June, July and August. Outside summer, it uses the standard weighted ensemble without additional hourly adjustments.

| Target season | 02:00–05:00 | 12:00–18:00 | Other hours |
| --- | ---: | ---: | ---: |
| Summer (June–August) | −3.5% | +7% | 0% |
| Rest of the year | 0% | 0% | 0% |

All hour ranges use Copenhagen local time, with the ending hour excluded.

## Experimental results

Historical evaluation results (MAE, RMSE and bias in MWh):

| Model | MAE | RMSE | MAPE (%) | Bias | R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seasonal Hour-Aware Ensemble | **68.5043** | 87.5099 | **4.0231** | 23.2346 | 0.9296 |
| Hour-Aware Ensemble | 68.5611 | **87.1225** | 4.0313 | 17.1380 | **0.9302** |
| Weighted Ensemble | 69.2421 | 89.0168 | 4.0610 | 11.7114 | 0.9271 |
| XGBoost Corrected | 71.1823 | 91.5475 | 4.1842 | 9.1735 | 0.9229 |
| LSTM Corrected | 71.8692 | 92.6371 | 4.2008 | 15.4452 | 0.9211 |
| Ensemble Peak +7% | 77.8517 | 99.4943 | 4.5156 | 46.5161 | 0.9089 |
| Double Hour-Aware Ensemble | 78.2087 | 100.4626 | 4.5094 | 40.5406 | 0.9072 |
| LSTM | 122.7789 | 152.8157 | 6.8617 | −119.4387 | 0.7852 |
| XGBoost | 128.9390 | 160.1962 | 7.1153 | −126.9574 | 0.7639 |
| Historical Average | 147.3067 | 184.7402 | 8.7217 | −35.6920 | 0.6861 |

The seasonal ensemble achieved approximately 53.5% lower MAE than the historical average baseline. However, its advantage over the Hour-Aware Ensemble is marginal, and the latter achieves better RMSE and R². Therefore, the dashboard uses the validation-based Hour-Aware Ensemble as the primary forecast and presents the seasonal model as an experimental alternative.

For the seasonal ensemble, 68.17% of historical forecasts were within 5% absolute percentage error, 95.78% within 10%, and 99.69% within 15%.

## Streamlit dashboard

The application includes an animated wind turbine banner, live weather-aware demand predictions, individual and ensemble forecasts, historical model comparisons, monthly performance, residual analysis and an explanation of the mathematical methodology.

The live forecast targets a single hourly interval 48 hours ahead, rather than producing a complete 48-hour demand curve.

### Running locally

With the exported model files and CSVs in the project directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser. The scikit-learn version should match the version used when exporting the preprocessing scalers.

### Project structure

```text
danish-demand-ai/
├── README.md
├── app.py
├── forecasting.py
├── requirements.txt
├── preprocessing_config.joblib
├── forecast_results.csv
├── model_metrics.csv
└── models/
    ├── xgboost_model.json
    └── lstm_model.pth
```

## Limitations and future work

The manual seasonal corrections were developed after inspecting the test period. Their results are therefore exploratory, not an independent estimate of generalization performance. In particular, June and the winter months are not represented in the final test period, so the seasonal rule requires prospective validation. The validation-based ensemble parameters were fitted separately from the test targets, but the choice to investigate hourly corrections was also informed by test inspection.

Furthermore, live weather forecast inputs may have different lead times from the fixed-lead historical forecasts used during training. Historical performance should not be interpreted as guaranteed live accuracy.

Future work could include rolling-origin evaluation, independent seasonal calibration, tracking live forecasts against subsequently published demand measurements and evaluating prediction uncertainty.

## Data sources

- [Energinet Energy Data Service](https://www.energidataservice.dk/)
- [Open-Meteo](https://open-meteo.com/)

