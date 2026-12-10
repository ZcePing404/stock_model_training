from __future__ import annotations

from pathlib import Path
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = ROOT / 'outputs'
CHARTS_DIR = OUTPUTS_DIR / 'charts' / 'baseline_improvements'
TABLES_DIR = OUTPUTS_DIR / 'baseline_improvements'

MODELS = ["XGBoost", "LSTM", "PatchTST", "StockMixer"]
HORIZONS = [1, 5, 21, 63, 126, 252]
BASELINE_REGRESSION = ["RandomWalk_ZeroReturn", "HistoricalMean"]
BASELINE_DIRECTION = ["AlwaysUP", "AlwaysDOWN", "HistoricalMean"]


def ensure_directories() -> None:

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(name: str) -> pd.DataFrame:

    path = OUTPUTS_DIR / name

    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    return pd.read_csv(path)


def pick_selected_configurations(validation_metrics: pd.DataFrame) -> pd.DataFrame:
    """Use the same validation-selected jobs as the main evaluation."""
    keys = ["model", "horizon_days", "input_window_days", "feature_mode",
            "selected_features", "selected_step"]
    selected = load_csv("best_configurations.csv").rename(
        columns={"selected_input_window_days": "input_window_days"}
    )
    result = selected[keys].merge(validation_metrics, on=keys, validate="one_to_one")
    if len(result) != len(selected):
        raise ValueError("Selected validation metrics are incomplete")
    return result[keys + ["rmse", "mae", "da_pct"]]


def merge_baselines(metrics: pd.DataFrame, baseline_metrics: pd.DataFrame, split: str) -> pd.DataFrame:

    rows: list[dict] = []

    for _, metric_row in metrics.iterrows():
        mask = (
            (baseline_metrics["model"] == metric_row["model"])
            & (baseline_metrics["horizon_days"] == metric_row["horizon_days"])
            & (baseline_metrics["input_window_days"] == metric_row["input_window_days"])
            & (baseline_metrics["feature_mode"] == metric_row["feature_mode"])
            & (baseline_metrics["selected_features"] == metric_row["selected_features"])
            & (baseline_metrics["selected_step"] == metric_row["selected_step"])
            & (baseline_metrics["split"] == split)
        )

        subset = baseline_metrics.loc[mask].copy()

        if subset.empty:
            continue

        baseline_lookup = {
            row["baseline"]: row
            for _, row in subset.iterrows()
        }

        zero_rmse = baseline_lookup["RandomWalk_ZeroReturn"]["rmse"]
        mean_rmse = baseline_lookup["HistoricalMean"]["rmse"]
        mean_da = baseline_lookup["HistoricalMean"]["da_pct"]
        up_da = baseline_lookup["AlwaysUP"]["da_pct"]
        down_da = baseline_lookup["AlwaysDOWN"]["da_pct"]
        best_direction_baseline = max(up_da, down_da)

        model_rmse = metric_row["rmse"]
        model_mse = model_rmse ** 2
        zero_mse = zero_rmse ** 2
        mean_mse = mean_rmse ** 2
        model_da = metric_row["da_pct"]

        record = dict(metric_row)
        record["split"] = split
        record["zero_return_rmse"] = zero_rmse
        record["historical_mean_rmse"] = mean_rmse
        record["always_up_da_pct"] = up_da
        record["always_down_da_pct"] = down_da
        record["historical_mean_da_pct"] = mean_da
        record["best_direction_baseline_da_pct"] = best_direction_baseline

        record["rmse_vs_zero_return_pct"] = (1 - model_rmse / zero_rmse) * 100
        record["rmse_vs_historical_mean_pct"] = (1 - model_rmse / mean_rmse) * 100
        record["mse_vs_zero_return_pct"] = (1 - model_mse / zero_mse) * 100
        record["mse_vs_historical_mean_pct"] = (1 - model_mse / mean_mse) * 100
        record["da_vs_always_up_pp"] = model_da - up_da
        record["da_vs_always_down_pp"] = model_da - down_da
        record["da_vs_historical_mean_pp"] = model_da - mean_da
        record["da_vs_best_direction_baseline_pp"] = model_da - best_direction_baseline

        rows.append(record)

    return pd.DataFrame(rows)


def save_tables(df: pd.DataFrame, name: str) -> Path:

    path = TABLES_DIR / name
    df.to_csv(path, index=False)
    return path


def pivot_for_heatmap(df: pd.DataFrame, value_column: str) -> pd.DataFrame:

    pivot = df.pivot(index="model", columns="horizon_days", values=value_column)
    pivot = pivot.reindex(index=MODELS, columns=HORIZONS)
    return pivot


def draw_heatmap(
    df: pd.DataFrame,
    value_column: str,
    title: str,
    colorbar_label: str,
    output_name: str,
) -> Path:

    heatmap = pivot_for_heatmap(df, value_column)
    values = heatmap.to_numpy(dtype=float)

    finite_values = values[np.isfinite(values)]

    if finite_values.size == 0:
        raise ValueError(f"No numeric values available for {value_column}.")

    value_limit = max(abs(float(finite_values.min())), abs(float(finite_values.max())))
    value_limit = max(value_limit, 1.0)

    fig, ax = plt.subplots(figsize=(11, 7), constrained_layout=True)

    image = ax.imshow(values, cmap="RdYlGn", vmin=-value_limit, vmax=value_limit, aspect="auto")

    ax.set_xticks(np.arange(len(HORIZONS)))
    ax.set_xticklabels([f"{h}d" for h in HORIZONS], fontsize=11)
    ax.set_yticks(np.arange(len(MODELS)))
    ax.set_yticklabels(MODELS, fontsize=11)

    ax.set_xlabel("Forecast horizon", fontsize=12)
    ax.set_ylabel("Model", fontsize=12)

    ax.set_xticks(np.arange(-0.5, len(HORIZONS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(MODELS), 1), minor=True)
    ax.grid(which="minor", color="#D0D0D0", linewidth=1)
    ax.tick_params(which="minor", bottom=False, left=False)

    for row_index in range(values.shape[0]):
        for col_index in range(values.shape[1]):
            value = values[row_index, col_index]

            if math.isnan(value):
                label = "—"
                text_color = "black"
            else:
                label = f"{value:+.2f}"
                text_color = "white" if abs(value) > value_limit * 0.55 else "black"

            ax.text(col_index, row_index, label, ha="center", va="center", fontsize=11, fontweight="semibold", color=text_color)

    fig.suptitle(title, fontsize=16, fontweight="bold")

    colorbar = fig.colorbar(image, ax=ax, shrink=0.92)
    colorbar.set_label(colorbar_label, fontsize=11)

    output_path = CHARTS_DIR / output_name
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return output_path


def build_validation_and_test_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    validation_metrics = load_csv("validation_metrics.csv")
    test_metrics = load_csv("all_metrics.csv")
    baseline_metrics = load_csv("baseline_metrics.csv")

    selected_keys = [
        "model",
        "horizon_days",
        "input_window_days",
        "feature_mode",
        "selected_features",
        "selected_step",
    ]

    selected_validation = pick_selected_configurations(validation_metrics)

    selected_test = pd.merge(
        selected_validation[selected_keys],
        test_metrics,
        on=selected_keys,
        how="left",
    )

    validation_all = merge_baselines(validation_metrics, baseline_metrics, split="validation")
    validation_selected = merge_baselines(selected_validation, baseline_metrics, split="validation")
    test_all = merge_baselines(test_metrics, baseline_metrics, split="test")
    test_selected = merge_baselines(selected_test, baseline_metrics, split="test")

    return validation_all, validation_selected, test_all, test_selected


def main() -> None:

    ensure_directories()

    validation_all, validation_selected, test_all, test_selected = build_validation_and_test_tables()

    saved_paths = [
        save_tables(validation_all, "validation_improvements_all.csv"),
        save_tables(validation_selected, "validation_improvements_selected.csv"),
        save_tables(test_all, "test_improvements_all.csv"),
        save_tables(test_selected, "test_improvements_selected.csv"),
    ]

    chart_paths = [
        draw_heatmap(
            validation_selected,
            value_column="rmse_vs_zero_return_pct",
            title="Validation RMSE Improvement vs Zero-Return Baseline",
            colorbar_label="Improvement (%)",
            output_name="validation_rmse_vs_zero_return_selected.png",
        ),
        draw_heatmap(
            test_selected,
            value_column="rmse_vs_zero_return_pct",
            title="Test RMSE Improvement vs Zero-Return Baseline",
            colorbar_label="Improvement (%)",
            output_name="test_rmse_vs_zero_return_selected.png",
        ),
        draw_heatmap(
            validation_selected,
            value_column="mse_vs_zero_return_pct",
            title="Validation MSE Improvement vs Zero-Return Baseline",
            colorbar_label="Improvement (%)",
            output_name="validation_mse_vs_zero_return_selected.png",
        ),
        draw_heatmap(
            test_selected,
            value_column="mse_vs_zero_return_pct",
            title="Test MSE Improvement vs Zero-Return Baseline",
            colorbar_label="Improvement (%)",
            output_name="test_mse_vs_zero_return_selected.png",
        ),
        draw_heatmap(
            validation_selected,
            value_column="da_vs_best_direction_baseline_pp",
            title="Validation DA Improvement vs Best Directional Baseline",
            colorbar_label="Improvement (pp)",
            output_name="validation_da_vs_best_direction_selected.png",
        ),
        draw_heatmap(
            test_selected,
            value_column="da_vs_best_direction_baseline_pp",
            title="Test DA Improvement vs Best Directional Baseline",
            colorbar_label="Improvement (pp)",
            output_name="test_da_vs_best_direction_selected.png",
        ),
    ]

    print(f"Saved validation_improvements_all.csv: {len(validation_all)} rows")
    print(f"Saved validation_improvements_selected.csv: {len(validation_selected)} rows")
    print(f"Saved test_improvements_all.csv: {len(test_all)} rows")
    print(f"Saved test_improvements_selected.csv: {len(test_selected)} rows")

    print("\nSaved chart files:")
    for path in chart_paths:
        print(path)

    print("\nSelection rule used:")
    print("For each model and forecast horizon, the selected configuration is the one with the lowest validation RMSE among all available input windows and feature configurations.")


if __name__ == "__main__":
    main()
