# ERCOT joint vs independent load forecasting

MIS 382N Advanced Machine Learning (Prof. Joydeep Ghosh), The University of Texas at Austin, Fall 2026
Team: Cole Pylant, Jennifer Xu, Anthony Truong, Nagasubramanian Thiyagarajan, Tzevon Lovejoy-Hall

**Blog:** **[anthonymtru.github.io/ML-Deep-Learning-Report](https://anthonymtru.github.io/ML-Deep-Learning-Report/)** (published with GitHub Pages from [`index.html`](index.html))

**Question.** Does forecasting ERCOT's eight weather zones jointly (one model sees all eight zones' recent load) produce better next-day hourly forecasts than forecasting each zone independently?

**Answer.** For the pretrained foundation models, yes, modestly: on the locked 2025 holdout, joint input lowered MAE by 2.61% (Timestral-28M) and 4.84% (TimesFM 3), with 95% block-bootstrap intervals above zero. The gain survives placebo, zone-order, history-length and bootstrap-block checks. For LightGBM we trained ourselves, no: joint input hurt on raw load and made no difference after MSTL decomposition (2024, exploratory).

## Repository layout

| Path | Contents |
|---|---|
| `index.html` | The blog (self-contained; open in any browser) |
| `notebooks/` | All Colab notebooks, numbered in run order (below) |
| `data/raw/` | ERCOT `Native_Load_YYYY.zip` archives, 2019–2025 |
| `data/processed/` | Canonical hourly table and forecast-origin manifests (output of Notebook 02) |
| `data/audit_reports/` | DST and May 2021 zone-sum mismatch checks |
| `results/` | Not stored in this repository (several files exceed GitHub's 25 MB limit). Download it from Dropbox, below |

### Results folder (Dropbox)

Every notebook output (metrics, bootstrap tables, predictions, figures and protocol files) is in one `results/` folder on Dropbox:

**[ERCOT `results/` folder on Dropbox](https://www.dropbox.com/scl/fo/4fn7wt6xnt69mp9147ngo/ANy7e1fbHpU1cwNMGrrz5ac?rlkey=jth7tixszm24f7cxkdmmwen1w&st=8k9is14y&dl=0)**

To use it, click **Download** on the Dropbox page (it saves a .zip), unzip it, and place the `results/` folder at the top level of this repository, next to `data/` and `notebooks/`. The analysis and figure notebooks then find their inputs without rerunning the forecasting notebooks. You don't need the folder to read the blog.

| Folder in `results/` | Written by | Contents |
|---|---|---|
| `baselines/` | Notebook 03 | Seasonal naive and LightGBM predictions and metrics on 2024; calendar baseline; training-period peak thresholds |
| `timestral_pilot/`, `timesfm3_pilot/` | Notebooks 04, 05 | 12-day pilot predictions, metrics, runtimes and protocols |
| `matched_pilot_comparison/` | Notebook 06 | Matched six-model pilot comparison and figures |
| `expanded_validation_2024/` | Notebook 07 | Full 2024 predictions for Timestral-28M and TimesFM 3, overall, zone, peak and interval metrics, runtimes |
| `expanded_validation_2024/extensions/` | Notebook 07 extensions | Robustness checks: 336- vs 672-hour lookback predictions, placebo and zone-order runs, 50/80/90% interval coverage |
| `expanded_validation_2024/slide_errorbars/` | Notebook 11B | 2024 MAE and paired-gain error bars used in the slides |
| `validation_diagnostics_2024/` | Notebook 07B | Daily, monthly, seasonal and zone MAE; interval diagnostics; runtime summary |
| `holdout_freeze_approval.json` | Notebook 08 | Configuration freeze record written before the holdout was opened |
| `holdout_2025/` | Notebook 09 | One-time 2025 holdout predictions and metrics |
| `final_analysis/` | Notebook 10 | Paired block bootstrap, zone and peak results, block-length sensitivity, cost vs accuracy, final figures |
| `mstl_residual_pilot_2024/` | Notebook 11 (MSTL pilot) | 60-date MSTL + residual LightGBM pilot, feature checkpoints, eight-model uncertainty analysis |
| `regional_diagnostics_2024/` | Notebook 12 | Zone load growth, correlations, hourly and weekday profiles, regional joint-gain error bars |
| `mstl_lgbm_joint_2024/` | Notebook 13 | MSTL + LightGBM 2 × 2 metrics, bootstrap, variance shares, figures and predictions |
| `lightgbm_recent_retraining_2024/` | Rolling LightGBM retraining | Monthly retraining predictions, three-LightGBM comparison, FWEST error figures |

`mstl_lgbm_joint_2024/predictions_validation_2024.csv.gz` is gzip-compressed. pandas reads it directly with `pd.read_csv(...)`.

## Setup

1. Open a notebook in Google Colab (File → Upload notebook, or open it from GitHub). CPU is enough; the foundation-model notebooks are slow on CPU.
2. The notebooks read and write under `/content/drive/MyDrive/AML_ERCOT_Project`. Copy this repository's `data/` folder (and the Dropbox `results/` folder, for the analysis notebooks) into a folder with that name in your Google Drive, or change the `PROJECT` path in the first code cell.
3. Each notebook installs what it needs in its first cells (pandas, NumPy, LightGBM 4.x, statsmodels, and the Timestral and TimesFM packages).
4. Run the notebooks in the order below. Raw data source: ERCOT hourly load archives, https://www.ercot.com/gridinfo/load/load_hist

## Run order

| Notebook | What it does |
|---|---|
| `ERCOT_01B_Anomaly_Investigation_Colab` | Audits the seven archives: hour-ending labels, 23-hour DST days, the 48-row May 17–18 2021 zone-sum mismatch |
| `ERCOT_02_Preprocessing_Colab` | Builds the canonical 61,368-hour table and forecast-origin manifests (1,748 training evenings 2019–2023, 362 in 2024, 361 in 2025) |
| `ERCOT_03_Baseline_Models_Colab` | Seasonal naive and LightGBM (one model per zone, fit on 2019–2023); training-period peak thresholds |
| `ERCOT_04_Timestral_Pilot_Colab`, `ERCOT_05_TimesFM3_Pilot_Colab`, `ERCOT_06_Matched_Pilot_Comparison_Colab` | 12-day pilots checking APIs, shapes, quantiles and target matching |
| `ERCOT_07_Expanded_Validation_2024_Colab`, `ERCOT_07B_Validation_Diagnostics_Colab` | Full 2024 validation for the foundation models and diagnostics; robustness extensions (672-hour history, placebo, zone order, 50/80/90% intervals) |
| `ERCOT_08_Freeze_Check_Colab` | Checks the configuration before the holdout is opened |
| `ERCOT_09_Holdout_Cleaned` | One-time 2025 holdout run |
| `ERCOT_10_Final_Analysis_Colab` | Paired 7-day block bootstrap, zone, peak and interval results; block-length, equal-weight zone and runtime checks |
| `ERCOT_11_Report_Figures_Colab`, `ERCOT_11B_Eight_Model_Comparison_Error_Bars_FIXED` | Report figures and error bars |
| `ERCOT_11_MSTL_Residual_LightGBM_Pilot` | Exploratory MSTL + residual LightGBM pilot (60 dates, 672-hour context) |
| `ERCOT_12_Regional_Demand_and_Model_Diagnostics_Colab` | Zone load growth, variability and correlation diagnostics |
| `ERCOT_13_MSTL_LightGBM_Joint_Full2024` | MSTL + LightGBM 2 × 2 on 2024: raw vs remainder, independent vs joint |

Exploratory 2024 follow-ups (robustness extensions, rolling LightGBM retraining, MSTL experiments) were run after the 2025 holdout was opened. They are reported as exploratory, not as new holdout results.

## Fixed protocol (main experiment)

- Task: at each daily forecast origin, predict the next 24 hourly loads for all eight zones from the previous 336 hours.
- Split: 2019–2023 fit, 2024 validation and all design decisions, 2025 holdout scored once after the configuration was frozen.
- Models: seasonal naive (same hour, previous week); LightGBM (250 trees, learning rate 0.05, 31 leaves, min 40 samples per leaf, L2 1.0, seed 42); `mistralai/Timestral-28M` and `google/timesfm-3.0-pytorch`, zero-shot, each independent and joint.
- Metrics: MAE, RMSE, WAPE, peak-hour MAE (training-period 95th-percentile thresholds), prediction-interval coverage and width.
- Uncertainty: paired daily MAE differences, 7-day moving-block bootstrap, 3,000 resamples.

## Known open items

- The monthly rolling-LightGBM retraining notebook (blog Figure 7) is not yet in `notebooks/`.

## Attribution

Pretrained models: Mistral AI Timestral-28M; Google Research TimesFM 3. Libraries: LightGBM, statsmodels (MSTL), pandas, NumPy, Matplotlib, joblib. Data: ERCOT. See the Canvas submission document for reused components and the statement on AI-assisted code.
