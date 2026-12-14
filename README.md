# Distribution Transformer Monitoring

A reusable machine-learning project based on the analysis in `ML.ipynb`. It
combines transformer overview and electrical readings, explores the resulting
dataset, compares classifiers, saves the best model, and predicts the
`MOG_A` (magnetic oil gauge indicator) state for new readings.

> **Safety notice:** This repository is a data-science prototype. It is not a
> protection relay, SCADA component, maintenance decision system, or closed-loop
> controller. Do not connect its output to transformer controls or use it as
> the sole basis for operational or safety decisions. The LQR and cyber-secure
> control material later in the notebook is conceptual; it is not implemented
> here as a physical control system.

## What this project does

The original notebook downloads two Kaggle datasets, joins `Overview.csv` and
`CurrentVoltage.csv` on `DeviceTimeStamp`, and trains models to predict
`MOG_A`. This project keeps that core workflow and packages it into a CLI and
testable Python modules:

1. **Prepare** the two sensor files with a validated one-to-one timestamp join.
2. **Analyze** the labeled records and generate a machine-readable data
   summary and target distribution chart.
3. **Train and compare** seven scikit-learn classifiers using a stratified
   holdout split.
4. **Save** the selected preprocessing/model pipeline and evaluation metrics.
5. **Predict** MOG_A class and fault probability for new sensor records.
6. **Run an offline demo** using generated synthetic data, without Kaggle
   credentials or external downloads.

The evaluated model family mirrors the notebook: logistic regression, SVM,
KNN, decision tree, random forest, Extra Trees, and AdaBoost. Each candidate
uses median imputation and feature standardization in a scikit-learn pipeline.
The best model is selected by macro F1, followed by fault-class recall and
accuracy. This selection favors performance across both classes rather than
raw accuracy alone.

## Repository layout

```text
.
├── ML.ipynb                         # Original exploratory notebook
├── README.md
├── pyproject.toml                   # Package metadata and dependencies
├── .streamlit/config.toml            # Light theme and portal colors
├── data/
│   ├── raw/                         # Put downloaded source CSVs here
│   ├── processed/                   # Merged training dataset output
│   └── samples/                     # Synthetic demo dataset output
├── models/                          # Saved model and comparison metrics
├── reports/                         # EDA and prediction outputs
├── src/transformer_monitor/
│   ├── dashboard.py                 # Browser dashboard
│   ├── analysis.py                  # Dataset summaries and chart
│   ├── cli.py                       # Command-line interface
│   ├── data.py                      # CSV merge and training validation
│   ├── models.py                    # Training, metrics, persistence, inference
│   └── synthetic.py                 # Offline synthetic data generator
└── tests/                           # Focused data, modeling, and EDA tests
```

Generated datasets, model binaries, and reports are ignored by Git. The
original notebook remains available for exploration and comparison.

## Requirements and installation

- Python 3.10 or later
- Internet access only for installing dependencies or downloading the original
  Kaggle data; the synthetic demo works offline once dependencies are installed

From PowerShell in this project folder:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If PowerShell prevents environment activation, call the environment's Python
directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

The install creates the `transformer-monitor` command. The equivalent module
invocation is `python -m transformer_monitor`.

## Web dashboard

Start the local browser dashboard from the project root:

```powershell
python -m streamlit run src/transformer_monitor/dashboard.py
```

Streamlit prints a local URL (usually `http://localhost:8501`) to open in your
browser. The portal includes:

- **Overview:** sensor trends and MOG_A class balance.
- **Explore data:** missing-value counts, numeric summaries, correlations,
  previews, and CSV export.
- **Train & compare:** run all seven classifiers, inspect holdout metrics, and
  download the comparison and selected model.
- **Predictions:** upload new sensor rows and download labeled predictions.
- **About:** project scope and model safety notes.

Select **Synthetic demo** in the sidebar to try the portal without source data.
For real data, upload a prepared CSV or upload both source CSVs and let the
portal validate and merge their timestamps. Model artifacts created by the
portal are saved under `models/dashboard/`; generated reports and data are
excluded from Git.

## Data setup

The notebook refers to these Kaggle datasets:

- [AI Transformer Monitoring](https://www.kaggle.com/datasets/sreshta140/ai-transformer-monitoring)
- [Electrical Fault Detection and Classification](https://www.kaggle.com/datasets/esathyaprakash/electrical-fault-detection-and-classification)

For the notebook's MOG_A workflow, download the source files from the AI
Transformer Monitoring dataset and place `Overview.csv` and
`CurrentVoltage.csv` in `data/raw/`. Follow Kaggle's current dataset terms and
access requirements. The electrical fault dataset is referenced by the
notebook, but the MOG_A training path described there uses the overview and
current/voltage files.

The source files must each have a `DeviceTimeStamp` column. Each timestamp must
be valid and unique within its file. The overview records must include
`MOG_A`; the other columns become candidate sensor features. Timestamps are
parsed as UTC and only exact matching timestamps are retained by the merge.
The target must have both labels `0` (normal) and `1` (fault), with at least two
rows from each class.

### Merge source files

```powershell
transformer-monitor prepare `
  --overview data/raw/Overview.csv `
  --current-voltage data/raw/CurrentVoltage.csv `
  --output data/processed/transformer.csv
```

You can also use CSVs you have already merged; they must contain `MOG_A`.

## Run the workflow

### 1. Explore the data

```powershell
transformer-monitor analyze `
  --data data/processed/transformer.csv `
  --output-dir reports/eda
```

This writes `data_summary.json` and `target_distribution.png`, including row
and column information, target counts, missing-value counts, and numeric
descriptive statistics.

### 2. Train and evaluate

```powershell
transformer-monitor train `
  --data data/processed/transformer.csv `
  --output-dir models `
  --test-size 0.2 `
  --seed 21
```

Training outputs:

- `models/mog_a_classifier.joblib`: selected fitted preprocessing/model
  pipeline and required feature names
- `models/model_comparison.csv`: holdout accuracy, balanced accuracy,
  macro F1, and fault recall for each candidate
- `models/evaluation.json`: per-model classification reports and confusion
  matrices, along with split and selection details

The holdout split is stratified and randomized to remain close to the
notebook's train/test method. For time-series deployment, evaluate a
chronological or grouped split on representative data as well; random splits
can overestimate performance when nearby observations are correlated.

### 3. Predict new readings

Pass a CSV containing the same sensor feature columns used for training. The
target and timestamp columns are not required for inference.

```powershell
transformer-monitor predict `
  --data path\to\new_readings.csv `
  --model models/mog_a_classifier.joblib `
  --output reports/predictions.csv
```

The prediction CSV contains the original input fields and three appended
columns:

- `MOG_A_prediction`: predicted class (`0` or `1`)
- `fault_probability`: estimated probability of class `1`
- `status`: `NORMAL` or `FAULT`

Missing sensor values are imputed by the fitted pipeline. Missing feature
columns are rejected, rather than silently substituted. Probability values
are model estimates, not calibrated failure probabilities or guarantees.

### 4. Try the offline demo

```powershell
transformer-monitor demo --rows 600 --seed 21
```

This creates `data/samples/synthetic_transformer.csv`, trains the same model
family, and saves artifacts under `models/demo/`. The synthetic readings are
generated only to smoke-test installation, training, and persistence. Demo
scores do **not** describe real transformer performance and must not be used
to assess equipment.

## Model and evaluation details

- **Target:** `MOG_A` as documented in the notebook.
- **Inputs:** numeric sensor columns excluding `DeviceTimeStamp` and `MOG_A`.
- **Missing features:** non-numeric entries and infinities are treated as
  missing; the pipeline imputes feature medians learned from the training
  partition only.
- **Validation split:** stratified holdout, default 80% train / 20% test,
  random seed 21.
- **Metrics:** accuracy, balanced accuracy, macro F1, and recall for the
  fault label. Detailed per-class precision/recall/F1 and confusion matrices
  are also saved.
- **Model choice:** highest macro F1; ties are broken by fault recall and then
  accuracy. This is a practical baseline, not a substitute for application-
  specific cost analysis and validation.

The current implementation assumes the MOG_A state is binary and represented
as `0`/`1`. Check label definitions, sensor units, missingness, class balance,
duplicate readings, and data leakage before training on another source.

## Development and tests

Run the focused automated test suite:

```powershell
python -m pytest
```

The tests cover timestamp alignment and duplicate handling, feature/target
validation, training and artifact persistence, inference input validation,
and report generation.

## Known limitations and next steps

- The dashboard is a local, batch-oriented interface: it does not connect to
  live sensors, a database, or a control network.
- The model requires labeled representative readings and independent
  validation before any real-world assessment.
- The notebook also mentions a separate electrical fault classification
  dataset and includes conceptual LQR/cybersecurity examples. These are not
  automatically combined with MOG_A training because their data schemas and
  control assumptions require separate validation.
- The project does not tune decision thresholds, perform time-series cross
  validation, or calibrate probabilities. These should be considered only
  with domain-reviewed requirements and representative data.

