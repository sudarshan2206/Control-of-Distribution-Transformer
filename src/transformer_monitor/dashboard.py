"""Streamlit dashboard for exploring, training, and using the classifier."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from transformer_monitor.data import (
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    merge_sensor_frames,
)
from transformer_monitor.models import load_model, predict_frame, train_and_compare
from transformer_monitor.synthetic import make_synthetic_data

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIRECTORY = PROJECT_ROOT / "models" / "dashboard"
MODEL_PATH = MODEL_DIRECTORY / "mog_a_classifier.joblib"


@st.cache_data(show_spinner=False)
def _read_csv_bytes(contents: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(contents))


@st.cache_data(show_spinner=False)
def _demo_data(rows: int, seed: int) -> pd.DataFrame:
    return make_synthetic_data(rows=rows, seed=seed)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --ink: #17243b;
            --muted: #718096;
            --teal: #0e8b83;
            --canvas: #f4f7fb;
        }
        .stApp { background: var(--canvas); color: var(--ink); }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #10243a 0%, #163b50 100%);
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label {
            color: #edf6f7;
        }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
            color: #afc4ce;
        }
        [data-testid="stSidebar"] [data-testid="stNumberInput"] input,
        [data-testid="stSidebar"] [data-testid="stNumberInput"] button {
            background: #ffffff !important;
            border-color: #d7e1e8 !important;
        }
        [data-testid="stAlert"] p { color: #34435a !important; }
        .portal-hero {
            padding: 1.7rem 2rem;
            margin: 0.3rem 0 1.4rem 0;
            border-radius: 22px;
            color: white;
            background: linear-gradient(120deg, #10243a 0%, #126b70 62%, #17a18d 100%);
            box-shadow: 0 14px 35px rgba(20, 67, 83, 0.15);
        }
        .portal-hero h1 { color: white; margin: 0.25rem 0; font-size: 2rem; }
        .portal-hero p { color: #d7eeee; margin: 0.4rem 0 0 0; }
        .portal-eyebrow {
            color: #a7e8d9;
            text-transform: uppercase;
            letter-spacing: 0.13em;
            font-size: 0.72rem;
            font-weight: 700;
        }
        div[data-testid="stMetric"] {
            background: white;
            border: 1px solid #e6edf2;
            padding: 1rem 1.1rem;
            border-radius: 16px;
            box-shadow: 0 4px 16px rgba(24, 47, 74, 0.04);
        }
        div[data-testid="stMetricLabel"] { color: var(--muted); }
        div.stButton > button, div.stDownloadButton > button {
            border-radius: 10px;
            border: 1px solid #d5e4e8;
            font-weight: 650;
        }
        div.stButton > button[kind="primary"] {
            color: white;
            background: linear-gradient(100deg, #087f78, #13a58d);
            border: 0;
        }
        .portal-note {
            background: #e8f4f2;
            border-left: 4px solid #148c7e;
            border-radius: 8px;
            padding: 0.7rem 0.9rem;
            color: #294d56;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _load_dataset(source: str) -> tuple[pd.DataFrame | None, str]:
    if source == "Synthetic demo":
        rows = st.sidebar.slider("Demo records", 100, 3000, 600, step=100)
        seed = st.sidebar.number_input("Demo seed", min_value=0, value=21, step=1)
        return _demo_data(rows, int(seed)), "Synthetic demo"

    if source == "Upload merged CSV":
        upload = st.sidebar.file_uploader(
            "Choose a merged sensor CSV",
            type=["csv"],
            help="The file should contain sensor columns and MOG_A for training.",
            key="merged_upload",
        )
        if upload is None:
            return None, "No file selected"
        try:
            return _read_csv_bytes(upload.getvalue()), upload.name
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
            st.sidebar.error(f"Could not read the CSV: {exc}")
            return None, upload.name

    overview_upload = st.sidebar.file_uploader(
        "Overview.csv", type=["csv"], key="overview_upload"
    )
    voltage_upload = st.sidebar.file_uploader(
        "CurrentVoltage.csv", type=["csv"], key="voltage_upload"
    )
    if overview_upload is None or voltage_upload is None:
        return None, "Upload both source files"
    try:
        overview = _read_csv_bytes(overview_upload.getvalue())
        current_voltage = _read_csv_bytes(voltage_upload.getvalue())
        return (
            merge_sensor_frames(overview, current_voltage),
            "Overview + CurrentVoltage",
        )
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        st.sidebar.error(f"Could not prepare these files: {exc}")
        return None, "Source file validation failed"


def _render_header(page: str, source_label: str) -> None:
    st.markdown(
        f"""
        <div class="portal-hero">
            <div class="portal-eyebrow">Distribution transformer intelligence</div>
            <h1>{page}</h1>
            <p>Explore sensor health, evaluate MOG_A models, and review predictions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"Data source: {source_label}")
    st.warning(
        "Prototype only · Not a protection relay or real-time control system. "
        "Never use predictions as the sole basis for operational or safety decisions.",
        icon="⚠️",
    )


def _render_overview(frame: pd.DataFrame) -> None:
    st.subheader("At a glance")
    target = (
        pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
        if TARGET_COLUMN in frame.columns
        else pd.Series(dtype=float)
    )
    valid_target = target.dropna()
    fault_rate = f"{valid_target.mean() * 100:.1f}%" if not valid_target.empty else "—"
    sensor_columns = [
        column
        for column in frame.columns
        if column not in {TARGET_COLUMN, TIMESTAMP_COLUMN}
    ]
    first, second, third, fourth = st.columns(4)
    first.metric("Sensor records", f"{len(frame):,}")
    second.metric("Sensor features", f"{len(sensor_columns):,}")
    third.metric("Fault-labeled rows", f"{int((valid_target == 1).sum()):,}")
    fourth.metric("Fault label rate", fault_rate)

    chart_column, balance_column = st.columns([1.7, 1])
    with chart_column:
        st.subheader("Sensor trend")
        numeric_columns = [
            column
            for column in sensor_columns
            if pd.to_numeric(frame[column], errors="coerce").notna().any()
        ]
        if numeric_columns:
            selected = st.selectbox("Choose a sensor", numeric_columns)
            chart_data = frame[[selected]].copy()
            chart_data[selected] = pd.to_numeric(chart_data[selected], errors="coerce")
            if TIMESTAMP_COLUMN in frame.columns:
                timestamps = pd.to_datetime(
                    frame[TIMESTAMP_COLUMN], errors="coerce", utc=True
                )
                chart_data = chart_data.assign(_timestamp=timestamps)
                chart_data = chart_data.dropna(subset=["_timestamp"]).set_index(
                    "_timestamp"
                )
                chart_data = chart_data.dropna(subset=[selected]).sort_index()
            else:
                chart_data = chart_data.dropna(subset=[selected])
            if len(chart_data) > 2500:
                chart_data = chart_data.iloc[
                    np.linspace(0, len(chart_data) - 1, 2500, dtype=int)
                ]
            st.line_chart(chart_data, height=300, color="#0e8b83")
        else:
            st.info("No numeric sensor features are available to plot.")

    with balance_column:
        st.subheader("MOG_A distribution")
        if not valid_target.empty:
            counts = valid_target.astype(int).value_counts().reindex(
                [0, 1], fill_value=0
            )
            st.bar_chart(
                pd.DataFrame(
                    {"Records": counts.to_numpy()},
                    index=["Normal · 0", "Fault · 1"],
                ),
                color="#0e8b83",
                height=300,
            )
        else:
            st.info("Upload labeled data with a MOG_A column to see class balance.")

    with st.expander("Preview sensor records"):
        st.dataframe(frame.head(12), width="stretch", hide_index=True)


def _render_explorer(frame: pd.DataFrame) -> None:
    st.subheader("Dataset explorer")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Missing values")
        missing = frame.isna().sum().sort_values(ascending=False)
        missing = missing[missing > 0]
        if missing.empty:
            st.success("No missing values found in the uploaded frame.")
        else:
            st.bar_chart(missing, color="#e09b57")
    with right:
        st.markdown("#### Target composition")
        if TARGET_COLUMN in frame.columns:
            target = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
            counts = target.value_counts(dropna=False).sort_index()
            st.bar_chart(counts, color="#0e8b83")
        else:
            st.info("MOG_A is not present. This dataset can still be used for inference.")

    numeric = frame.select_dtypes(include="number")
    if not numeric.empty:
        st.markdown("#### Numeric sensor summary")
        st.dataframe(
            numeric.describe().transpose().round(3),
            width="stretch",
        )
        if numeric.shape[1] > 1:
            with st.expander("Sensor correlation matrix"):
                st.dataframe(
                    numeric.corr().round(2),
                    width="stretch",
                )
    st.markdown("#### Data preview")
    st.dataframe(frame.head(100), width="stretch", hide_index=True)
    st.download_button(
        "Download current dataset",
        data=frame.to_csv(index=False).encode("utf-8"),
        file_name="transformer_sensor_data.csv",
        mime="text/csv",
    )


def _render_training(frame: pd.DataFrame) -> None:
    st.subheader("Train and compare classifiers")
    st.write(
        "Evaluate seven classifiers on a stratified holdout set. The selected "
        "pipeline and its evaluation reports are saved for later predictions."
    )
    if TARGET_COLUMN not in frame.columns:
        st.info("Choose labeled training data containing a binary MOG_A column.")
        return

    options, action = st.columns([1, 2])
    with options:
        test_size = st.slider("Holdout fraction", 0.1, 0.5, 0.2, 0.05)
        seed = st.number_input("Random seed", min_value=0, value=21, step=1)
    with action:
        st.markdown(
            '<div class="portal-note">Model selection prioritizes macro F1, '
            'then fault recall, then accuracy.</div>',
            unsafe_allow_html=True,
        )
        st.write("")
        train_clicked = st.button(
            "Train models", type="primary", use_container_width=True
        )

    if train_clicked:
        try:
            with st.spinner("Training and comparing seven models..."):
                comparison = train_and_compare(
                    frame,
                    output_dir=MODEL_DIRECTORY,
                    test_size=test_size,
                    seed=int(seed),
                )
                artifact = load_model(MODEL_PATH)
                with (MODEL_DIRECTORY / "evaluation.json").open(
                    encoding="utf-8"
                ) as report_file:
                    evaluation = json.load(report_file)
            st.session_state["dashboard_comparison"] = comparison
            st.session_state["dashboard_artifact"] = artifact
            st.session_state["dashboard_evaluation"] = evaluation
            st.success(f"Training complete. Best model: {artifact['model_name']}.")
        except (ValueError, OSError) as exc:
            st.error(f"Training could not be completed: {exc}")

    comparison = st.session_state.get("dashboard_comparison")
    if comparison is None and (MODEL_DIRECTORY / "model_comparison.csv").is_file():
        try:
            comparison = pd.read_csv(MODEL_DIRECTORY / "model_comparison.csv")
        except (OSError, pd.errors.ParserError) as exc:
            st.error(f"Could not read the saved model comparison: {exc}")

    if comparison is not None:
        st.markdown("#### Holdout performance")
        st.bar_chart(
            comparison.set_index("model")[["f1_macro", "fault_recall", "accuracy"]],
            stack=False,
            height=330,
        )
        st.dataframe(
            comparison.style.format(
                {
                    "accuracy": "{:.1%}",
                    "balanced_accuracy": "{:.1%}",
                    "f1_macro": "{:.1%}",
                    "fault_recall": "{:.1%}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download comparison CSV",
            data=comparison.to_csv(index=False).encode("utf-8"),
            file_name="model_comparison.csv",
            mime="text/csv",
        )

    artifact = st.session_state.get("dashboard_artifact")
    if artifact is None and MODEL_PATH.is_file():
        try:
            artifact = load_model(MODEL_PATH)
        except (OSError, ValueError) as exc:
            st.error(f"Could not load the saved model: {exc}")
    if artifact is not None:
        st.caption(
            f"Saved model: {artifact['model_name']} · "
            f"{len(artifact['feature_columns'])} expected sensor features"
        )
        try:
            st.download_button(
                "Download trained model",
                data=MODEL_PATH.read_bytes(),
                file_name="mog_a_classifier.joblib",
                mime="application/octet-stream",
            )
        except OSError as exc:
            st.error(f"Could not read the saved model file: {exc}")


def _render_predictions() -> None:
    st.subheader("Predict MOG_A for new readings")
    artifact = st.session_state.get("dashboard_artifact")
    if artifact is None and MODEL_PATH.is_file():
        try:
            artifact = load_model(MODEL_PATH)
        except (OSError, ValueError) as exc:
            st.error(f"Could not load the saved model: {exc}")
            return
    if artifact is None:
        st.info("Train a model first from the Train & compare page.")
        return

    st.caption(
        f"Using {artifact['model_name']} · "
        f"{len(artifact['feature_columns'])} required sensor features"
    )
    upload = st.file_uploader(
        "Upload a CSV of new sensor readings",
        type=["csv"],
        key="prediction_upload",
    )
    if upload is None:
        st.info("CSV must include all sensor columns used when this model was trained.")
        return

    contents = upload.getvalue()
    upload_key = hashlib.sha256(contents).hexdigest()
    try:
        prediction_input = _read_csv_bytes(contents)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        st.error(f"Could not read the prediction CSV: {exc}")
        return

    st.caption(f"{len(prediction_input):,} rows · {len(prediction_input.columns)} columns")
    if st.button("Run predictions", type="primary"):
        try:
            predictions = predict_frame(prediction_input, artifact)
            output = pd.concat(
                [
                    prediction_input.reset_index(drop=True),
                    predictions.reset_index(drop=True),
                ],
                axis=1,
            )
            st.session_state["dashboard_prediction_key"] = upload_key
            st.session_state["dashboard_predictions"] = output
        except ValueError as exc:
            st.error(f"Prediction could not be completed: {exc}")

    output = st.session_state.get("dashboard_predictions")
    if (
        output is None
        or st.session_state.get("dashboard_prediction_key") != upload_key
    ):
        return

    status_counts = output["status"].value_counts()
    fault_count = int(status_counts.get("FAULT", 0))
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("Rows scored", f"{len(output):,}")
    metric_b.metric("Predicted fault", f"{fault_count:,}")
    metric_c.metric(
        "Mean fault probability",
        f"{output['fault_probability'].mean() * 100:.1f}%",
    )
    st.bar_chart(status_counts, color="#0e8b83")
    st.dataframe(output.head(100), width="stretch", hide_index=True)
    st.download_button(
        "Download predictions",
        data=output.to_csv(index=False).encode("utf-8"),
        file_name="transformer_predictions.csv",
        mime="text/csv",
    )


def _render_about() -> None:
    st.subheader("About this portal")
    st.markdown(
        """
        This dashboard packages the repository's transformer-monitoring
        workflow into one browser interface:

        - **Overview:** sensor trends and MOG_A class balance.
        - **Explore data:** missing values, numeric summaries, correlations,
          and CSV export.
        - **Train & compare:** seven classifiers, holdout metrics, model and
          report downloads.
        - **Predictions:** upload new sensor rows and export predictions with
          estimated fault probabilities.

        The synthetic demo is generated locally and is useful only for trying
        the software. It is not representative operating data. Actual
        performance depends on representative, correctly labeled sensor
        readings and independent engineering validation.
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="Transformer Monitor",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()

    st.sidebar.markdown("## ⚡ GRIDPULSE")
    st.sidebar.caption("TRANSFORMER MONITORING PORTAL")
    source = st.sidebar.selectbox(
        "Data source",
        ["Synthetic demo", "Upload merged CSV", "Upload source pair"],
    )
    frame, source_label = _load_dataset(source)
    st.sidebar.divider()
    page = st.sidebar.radio(
        "Workspace",
        ["Overview", "Explore data", "Train & compare", "Predictions", "About"],
        label_visibility="collapsed",
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("ML prototype · MOG_A classification")

    _render_header(page, source_label)
    if frame is None:
        st.info(
            "Select the synthetic demo or upload your transformer sensor data "
            "from the sidebar to get started."
        )
        if page == "Predictions":
            _render_predictions()
        elif page == "About":
            _render_about()
        return

    if frame.empty:
        st.error("The selected dataset contains no rows.")
        return

    if source == "Synthetic demo":
        st.info(
            "You are viewing generated sample records. Demo metrics and "
            "predictions are not evidence of real-world model performance.",
            icon="ℹ️",
        )

    if page == "Overview":
        _render_overview(frame)
    elif page == "Explore data":
        _render_explorer(frame)
    elif page == "Train & compare":
        _render_training(frame)
    elif page == "Predictions":
        _render_predictions()
    else:
        _render_about()


if __name__ == "__main__":
    main()
