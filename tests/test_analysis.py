from transformer_monitor.analysis import analyze_dataset
from transformer_monitor.synthetic import make_synthetic_data


def test_analysis_writes_summary_and_target_plot(tmp_path):
    report = analyze_dataset(make_synthetic_data(rows=40), tmp_path)

    assert report["rows"] == 40
    assert report["target_column"] == "MOG_A"
    assert (tmp_path / "data_summary.json").is_file()
    assert (tmp_path / "target_distribution.png").is_file()

