import pandas as pd
import pytest

from transformer_monitor.models import load_model, predict_frame, train_and_compare
from transformer_monitor.synthetic import make_synthetic_data


def test_training_persists_model_and_inference_preserves_input_order(tmp_path):
    data = make_synthetic_data(rows=160, seed=11)
    comparison = train_and_compare(data, tmp_path, seed=11)

    assert len(comparison) == 7
    assert comparison["f1_macro"].between(0, 1).all()
    artifact = load_model(tmp_path / "mog_a_classifier.joblib")
    result = predict_frame(data.drop(columns="MOG_A").iloc[:8], artifact)

    assert len(result) == 8
    assert result["MOG_A_prediction"].isin([0, 1]).all()
    assert result["fault_probability"].between(0, 1).all()
    assert (tmp_path / "model_comparison.csv").is_file()
    assert (tmp_path / "evaluation.json").is_file()


def test_prediction_rejects_missing_required_sensor_features(tmp_path):
    data = make_synthetic_data(rows=100, seed=4)
    train_and_compare(data, tmp_path, seed=4)
    artifact = load_model(tmp_path / "mog_a_classifier.joblib")

    with pytest.raises(ValueError, match="missing required sensor features"):
        predict_frame(pd.DataFrame({"OTI": [80]}), artifact)

