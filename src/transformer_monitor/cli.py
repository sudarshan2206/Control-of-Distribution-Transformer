"""Command-line entry points for the transformer monitoring project."""

import argparse
from pathlib import Path

import pandas as pd

from transformer_monitor.analysis import analyze_dataset
from transformer_monitor.data import merge_sensor_files
from transformer_monitor.models import load_model, predict_frame, train_and_compare
from transformer_monitor.synthetic import write_synthetic_data


def _read_csv(path: str) -> pd.DataFrame:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"CSV file not found: {source}")
    return pd.read_csv(source)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transformer-monitor",
        description="Train and use a distribution-transformer MOG_A classifier.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser(
        "prepare", help="Merge Overview.csv and CurrentVoltage.csv by timestamp."
    )
    prepare.add_argument("--overview", required=True, help="Path to Overview.csv.")
    prepare.add_argument(
        "--current-voltage", required=True, help="Path to CurrentVoltage.csv."
    )
    prepare.add_argument("--output", default="data/processed/transformer.csv")

    train = commands.add_parser("train", help="Compare classifiers and save the best.")
    train.add_argument("--data", required=True, help="Merged, labeled sensor CSV.")
    train.add_argument("--output-dir", default="models")
    train.add_argument("--test-size", type=float, default=0.2)
    train.add_argument("--seed", type=int, default=21)

    predict = commands.add_parser("predict", help="Run inference on an unlabeled CSV.")
    predict.add_argument("--data", required=True, help="Sensor records CSV.")
    predict.add_argument("--model", default="models/mog_a_classifier.joblib")
    predict.add_argument("--output", default="reports/predictions.csv")

    analyze = commands.add_parser("analyze", help="Write an EDA summary and plot.")
    analyze.add_argument("--data", required=True, help="Sensor CSV to analyze.")
    analyze.add_argument("--output-dir", default="reports/eda")

    demo = commands.add_parser(
        "demo", help="Run an offline demo using clearly synthetic sensor data."
    )
    demo.add_argument("--rows", type=int, default=600)
    demo.add_argument("--seed", type=int, default=21)
    demo.add_argument("--output-dir", default="models/demo")

    return parser


def main() -> None:
    args = _build_parser().parse_args()

    if args.command == "prepare":
        merged = merge_sensor_files(args.overview, args.current_voltage)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(output, index=False)
        print(f"Merged {len(merged)} timestamped rows to {output}")
    elif args.command == "train":
        frame = _read_csv(args.data)
        comparison = train_and_compare(
            frame,
            output_dir=args.output_dir,
            test_size=args.test_size,
            seed=args.seed,
        )
        print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
        print(f"Best model and evaluation files saved in {Path(args.output_dir)}")
    elif args.command == "predict":
        frame = _read_csv(args.data)
        artifact = load_model(args.model)
        predictions = predict_frame(frame, artifact)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([frame.reset_index(drop=True), predictions.reset_index(drop=True)], axis=1).to_csv(
            output, index=False
        )
        print(f"Predictions for {len(predictions)} rows saved to {output}")
    elif args.command == "analyze":
        summary = analyze_dataset(_read_csv(args.data), args.output_dir)
        print(
            f"Analyzed {summary['rows']} rows and {len(summary['columns'])} columns. "
            f"Reports saved in {Path(args.output_dir)}"
        )
    elif args.command == "demo":
        data_path = write_synthetic_data(
            Path("data/samples/synthetic_transformer.csv"),
            rows=args.rows,
            seed=args.seed,
        )
        print(
            "WARNING: the generated records are synthetic and are only intended "
            "to verify the software workflow."
        )
        comparison = train_and_compare(
            _read_csv(str(data_path)),
            output_dir=args.output_dir,
            seed=args.seed,
        )
        print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
        print(f"Demo data: {data_path}")
        print(f"Demo artifacts: {Path(args.output_dir)}")


if __name__ == "__main__":
    main()

