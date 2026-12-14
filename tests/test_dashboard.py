from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_starts_with_demo_overview():
    dashboard = (
        Path(__file__).parents[1]
        / "src"
        / "transformer_monitor"
        / "dashboard.py"
    )

    app = AppTest.from_file(str(dashboard)).run(timeout=60)

    assert not app.exception
    assert any("Overview" in element.value for element in app.markdown)


def test_dashboard_can_train_from_its_training_page():
    dashboard = (
        Path(__file__).parents[1]
        / "src"
        / "transformer_monitor"
        / "dashboard.py"
    )
    app = AppTest.from_file(str(dashboard)).run(timeout=60)
    app.radio[0].set_value("Train & compare").run(timeout=60)

    assert any(
        "Train and compare classifiers" in element.value for element in app.subheader
    )
    app.button[0].click().run(timeout=120)

    assert not app.exception
    assert any("Training complete" in element.value for element in app.success)
