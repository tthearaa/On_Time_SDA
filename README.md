# E-commerce delivery performance: statistics project

Statistical analysis of delivery performance in the Olist Brazilian E-Commerce dataset (96,470 delivered orders).

Data: Olist Brazilian E-Commerce Public Dataset, Kaggle, CC BY-NC-SA 4.0
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

## What is in this folder

| Path | What it is |
| --- | --- |
| `out/olist_delivered_clean.csv` | The cleaned dataset: one row per delivered order |
| `out/cleaning_log.csv` | Every cleaning step, with rows in and rows out |
| `out/stats.json` | All results of the analysis |
| `src/stats_analysis.py` | The analysis: all 8 required items |
| `src/stats_dashboard.py` | Dashboard that shows the results as charts |
| `src/01_ingest.py`, `src/02_transform.py` | The cleaning code (raw CSV files to cleaned data) |
| `staging/delivered.parquet`, `staging/orders.parquet` | The cleaned data in the format the analysis reads |

## Run it

Run every command from inside this folder. Python 3.11 or newer is needed.

### 1. Install the packages

```powershell
pip install -r requirements.txt
```

If pip says a version cannot be found, install without the pinned versions:

```powershell
pip install numpy pandas pyarrow scipy statsmodels streamlit plotly
```

### 2. Re-run the analysis

```powershell
python src/stats_analysis.py
```

It prints nothing and rewrites `out/stats.json`. The cleaned data it needs is already in `staging/`.

### 3. Open the dashboard

```powershell
streamlit run src/stats_dashboard.py
```

It opens in the browser at http://localhost:8501. Use the sidebar to move between the sections:
descriptive statistics, exploratory analysis, distributions, hypothesis tests, ANOVA, chi-square,
correlation and regression, time series. Press `Ctrl+C` in the terminal to stop it.

## Rebuild the cleaned data from the raw files (optional)

1. Download the dataset from the Kaggle link above and put the 9 CSV files directly in `raw\`.
2. Run:

```powershell
python src/01_ingest.py
python src/02_transform.py
python src/stats_analysis.py
```

`01_ingest.py` converts the CSV files to Parquet in `landing/`. `02_transform.py` cleans them into `staging/`
and rewrites `out/olist_delivered_clean.csv` and `out/cleaning_log.csv`.

## Reproducibility

Re-running `stats_analysis.py` gives the same results. The three Holt-Winters forecast error figures can
differ from the fifth significant figure on a different computer, because the model is fitted by a numerical optimiser.

## Shared work

The cleaning code (`01_ingest.py`, `02_transform.py`) and the cleaned dataset are also used in our Data
Engineering class project on the same topic. The statistical analysis and the dashboard belong to this project only.

## Common errors

| Error | Fix |
| --- | --- |
| `ModuleNotFoundError: No module named ...` | Run step 1 |
| `FileNotFoundError: ...raw\olist_orders_dataset.csv` | The raw CSV files are only needed for the optional rebuild; put them in `raw\` |
| `streamlit` is not recognized | `python -m streamlit run src/stats_dashboard.py` |
