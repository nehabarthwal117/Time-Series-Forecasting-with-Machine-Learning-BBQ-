# Forecasting BBQ Sauce Sales with Machine Learning

Group project for **Digital Transformation of Organizations**
(M.Sc. Data Science for Society and Business, Constructor University Bremen).

Team: Morne Jeffrey Magerman, Neha Barthwal, Nilesh Vatsyayan, Pelin Kımız, Tayaphon Rodsai, Yvette Maria Monari

## Question

Can machine learning predict daily BBQ sauce sales better than a simple seasonal baseline
(the training-period median for each calendar month)? We also test whether weather,
German school holidays and Google Trends add useful information.

## Data

| File | What it contains |
|---|---|
| `data/bbq_sauce_sales.csv` | Daily bottles sold, 3 Jan 2021 – 29 Jul 2026 (1,385 recorded days, 649 calendar days with no record) |
| `data/climate_data_2026.csv` | National daily weather for Germany on the same dates (temperature, rain, sunshine) |
| `data/germany_school_holidays_raw.csv` | School holiday periods for all 16 federal states |
| `data/germany_school_holidays_daily.csv` | Daily count and share of states on school holiday |
| `data/google_trends_bbq_germany.csv`, `data/google_trends_grillsauce_germany.csv` | Raw monthly Google Trends exports for Germany |
| `data/bbq_enriched_historical.csv` | Sales + weather + holiday + calendar features (built in `src/BBQ_Additional_Data_EDA.ipynb`) |
| `data/bbq_google_trends_monthly.csv` | Monthly sales totals + Google Trends indices |
| `data/bbq_future_calendar_features.csv` | Calendar and holiday features for the 30 forecast days (no sales) |

## Notebooks

Run them in this order:

1. `DSSB_BBQ_EDA.ipynb`: exploratory analysis (missing dates, 2024 reporting shift, skew, seasonality, weather correlations, autocorrelation)
2. `src/BBQ_Additional_Data_EDA.ipynb`: adds school holidays and Google Trends, and writes the enriched CSV files
3. `src/BBQ_Forecasting_Model.ipynb`: main model: 180-day chronological holdout, SVR / tree models / RNN / LSTM, weather test, 30-day forecast, reorder-point example
4. `src/BBQ_All_CSV_Model_Comparison.ipynb`: compares original vs. enriched daily features, and a monthly model with Google Trends

`src/EDA.ipynb` is a second copy of the EDA notebook, set up to run locally. `src/models/` holds output files from an early version of the model and is not used in the final results.

## How to run

```
pip install -r requirements.txt
jupyter notebook
```

The notebooks look for the `data/` folder from where they are opened, so open them from inside this repository.

## Main result

On the 2026 holdout period (31 Jan – 29 Jul 2026), the best model (SVR) had an MAE of 626.94 bottles per recorded day.
The monthly-median baseline had 627.07. With the data we have, machine learning did not clearly beat the simple baseline.
See the project report for details and limitations.
