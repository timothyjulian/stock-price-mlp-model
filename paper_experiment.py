"""Reconstruct Julian et al. (2023), doi:10.1016/j.procs.2023.10.601.

    python paper_experiment.py          # replay the archived July 19 predictions
    python paper_experiment.py train    # train the published 2 x 1000 model
    python paper_experiment.py grid     # search all 135 Table 1 configurations

See README.md for installation and reproduction notes.
XYZ is the paper's alias. Supply --csv FILE with Date, High, Low, Open,
Close and Volume, or set PAPER_TICKER privately for a Yahoo download.
Only the verified price table is cached in out/paper.
The published scores include training rows. They measure historical fit.
The paper's MEMPR (Eq. 6) equals WAPE on this positive-price series.
"""

import argparse
import json
import os
import random
from itertools import product
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from technical_indicators import TechnicalIndicators


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "out" / "paper"
ARCHIVE = ROOT / "predict" / "xyz-2021-07-19.csv"
CACHE_NAME = "XYZ-2021-07-19.csv"
START, END = "2004-06-08", "2021-07-19"
PRICES = ["High", "Low", "Open", "Close"]
HORIZON = 7
PUBLISHED = (1000, 2, 0.0001, 100)  # units, hidden layers, learning rate, epochs
GRID = tuple(product((10, 100, 1000), range(1, 6), (0.0001, 0.001, 0.01), (50, 100, 200)))


def yahoo_history():
    """Fetch the private symbol without saving provider metadata."""
    ticker = os.environ.get("PAPER_TICKER", "").strip()
    if not ticker or ticker.upper() == "XYZ":
        raise SystemExit("XYZ is an alias. Supply --csv FILE or set PAPER_TICKER privately.")
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(ticker, safe='')}"
           "?period1=1086480000&period2=1627776000&interval=1d")
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    try:
        with urlopen(request, timeout=30) as response:
            payload = json.load(response)
    except (OSError, ValueError):
        raise ValueError("Yahoo Finance download failed. Check PAPER_TICKER or supply --csv FILE.") from None
    chart = payload["chart"]
    if chart["error"] or not chart["result"]:
        raise ValueError("No Yahoo Finance history returned. Check PAPER_TICKER or supply --csv FILE.")
    result = chart["result"][0]
    dates = pd.to_datetime(result["timestamp"], unit="s").normalize()
    frame = pd.DataFrame(result["indicators"]["quote"][0], index=dates).rename(columns=str.title)
    frame["Adj Close"] = result["indicators"]["adjclose"][0]["adjclose"]
    return frame


def load_history(csv_path=None):
    cache = OUTPUT / CACHE_NAME
    if csv_path is not None or cache.is_file():
        csv_path = csv_path if csv_path is not None else cache
        frame = pd.read_csv(csv_path, index_col="Date", parse_dates=["Date"])
    else:
        frame = yahoo_history()
    fields = PRICES + ["Volume"]
    required = fields + (["Adj Close"] if "Adj Close" in frame else [])
    frame = frame.sort_index().loc[START:END].dropna(subset=required)
    frame = frame[fields].astype(float)
    frame.index.name = "Date"
    if frame.empty or frame.index.has_duplicates:
        raise ValueError("Expected distinct XYZ trading dates in the paper's date range.")

    # Undo a post-sample split only when both endpoints match the adjusted series.
    if tuple(frame["Close"].iloc[[0, -1]]) == (177.5, 6005.0):
        frame[PRICES] *= 5
        frame["Volume"] /= 5

    # Reconstruct the 2021 sample in memory. The Yahoo notebook's date
    # checkpoints first shift between rows 3700 and 3800. Compared with
    # Fig. 6 and Var(y) = RMSE^2 / (1 - R2), the newer feed has an excess
    # close sum of 29,850 and sum of squares of 885,337,500. These two
    # inferred differences explain both totals and the notebook trend count.
    extra = "2019-06-19"
    if (len(frame) == 4250 and extra in frame.index
            and tuple(frame.loc[extra, PRICES]) == (29800, 29450, 29500, 29700)):
        frame = frame.drop(pd.Timestamp(extra))
    if "2013-04-23" in frame.index and tuple(frame.loc["2013-04-23"]) == (10900,) * 4 + (0,):
        frame.loc["2013-04-23", PRICES] = [10800, 10700, 10800, 10750]

    # A positional prediction archive must never be silently paired with a new series.
    means = [12047.570016, 11801.453283, 11931.074959, 11926.376795, 22293040]
    if (len(frame) != 4249 or frame.index[0] != pd.Timestamp(START)
            or frame.index[-1] != pd.Timestamp(END)
            or not np.allclose(frame.mean(), means, rtol=0, atol=[1e-6] * 4 + [5])):
        raise ValueError("History differs from Fig. 6. Supply the original Yahoo data with --csv.")
    return frame.reset_index()


def prepare(history):
    # The notebook's 13 numeric columns are 12 inputs and one shifted close.
    # Match the notebook's scaling before splitting, including validation
    # rows in the extrema. Keep y in IDR as in the original training code.
    rows = TechnicalIndicators().applyAll(history)
    inputs = rows.drop(columns=["Date", "Close"]).to_numpy()
    y = rows["Close"].to_numpy()[HORIZON:]
    scaler = MinMaxScaler().fit(inputs[:-HORIZON])
    x = scaler.transform(inputs)
    if x.shape != (4220, 12) or len(y) != 4213 or not np.isfinite(x).all():
        raise ValueError("Unexpected features or target count after moving averages and shifting.")
    return rows, x, y


def fit_model(x, y, config, seed, verbose=2):
    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:
        if exc.name != "tensorflow":
            raise
        raise SystemExit("Training requires TensorFlow. Run python -m pip install -r requirements-train.txt") from exc

    units, depth, rate, epochs = config
    tf.keras.backend.clear_session()
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    def rmse(actual, predicted):
        return tf.sqrt(tf.reduce_mean(tf.square(predicted - actual)))

    # Table 1 specifies He uniform for both weights and biases. The older
    # saved model instead used Glorot for the first and last kernels.
    model = tf.keras.Sequential([tf.keras.Input(shape=(x.shape[1],))])
    for _ in range(depth):
        model.add(tf.keras.layers.Dense(units, activation="relu",
                                        kernel_initializer="he_uniform", bias_initializer="he_uniform"))
    model.add(tf.keras.layers.Dense(1, activation="linear",
                                    kernel_initializer="he_uniform", bias_initializer="he_uniform"))
    model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=rate, momentum=0.8), loss=rmse)
    model.fit(x[:len(y)], y[:, None], validation_split=0.2, shuffle=True,
              batch_size=10, epochs=epochs, verbose=verbose,
              callbacks=[tf.keras.callbacks.TerminateOnNaN()])
    predictions = model.predict(x, batch_size=10, verbose=0).ravel()
    return model, predictions


def train(x, y, configs, seed, directory):
    """Rank candidates by RMSE on the project's chronological 20% validation split."""
    split = int(len(y) * 0.8)
    best_rmse = np.inf
    best_predictions = None
    trials = []
    columns = ["units", "layers", "rate", "epochs", "seed", "validation_RMSE"]
    for index, config in enumerate(configs, 1):
        print(f"Trial {index}/{len(configs)} {config}, seed {seed}", flush=True)
        model, predictions = fit_model(x, y, config, seed, verbose=2 if len(configs) == 1 else 0)
        error = predictions[split:len(y)].astype(float) - y[split:]
        score = np.sqrt(np.mean(error ** 2)) if np.isfinite(predictions).all() else np.inf
        trials.append((*config, seed, score))
        pd.DataFrame(trials, columns=columns).to_csv(directory / "trials.csv", index=False)
        if score < best_rmse:
            best_rmse, best_predictions = score, predictions
            model.save(str(directory / "model.h5"), include_optimizer=False)
    if best_predictions is None:
        raise ValueError("No training run produced finite predictions.")
    print(f"Best validation RMSE ({len(y) - split} rows) = {best_rmse:.6f} IDR")
    return best_predictions


def wape(actual, predicted):
    """Weighted absolute percentage error as a fraction, using absolute actuals."""
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if actual.ndim != 1 or actual.shape != predicted.shape:
        raise ValueError("WAPE requires two aligned one-dimensional series.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("WAPE requires finite values.")
    denominator = np.abs(actual).sum()
    if denominator == 0:
        raise ValueError("WAPE is undefined when the sum of absolute actuals is zero.")
    return np.abs(actual - predicted).sum() / denominator


def evaluate(y, predictions):
    """Table 2 uses all shifted pairs, including training rows. Exclude future values."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(predictions, dtype=np.float64)
    if p.shape != (len(y) + HORIZON,) or not np.isfinite(p).all():
        raise ValueError("Expected one finite prediction per feature row.")
    if np.any(y <= 0) or np.var(y) == 0:
        raise ValueError("The paper's MAPE and R2 require positive, varying closing prices.")
    # For positive prices, Eq. 6 reduces to sum(|y - p|) / sum(|y|).
    ratio = wape(y, p[:-HORIZON])
    error = p[:-HORIZON] - y
    mse = np.mean(error ** 2)
    return {
        "RMSE": np.sqrt(mse),
        "R2": 1 - mse / np.var(y),
        "MAE": np.mean(np.abs(error)),
        "MAPE": np.mean(np.abs(error) / y),
        "WAPE": ratio,
        "MEMPR": ratio,
    }


def prediction_frame(rows, predictions, ratio):
    # The 2021 notebook labeled the forecast July 20-28. Yahoo's next seven
    # actual bars start on July 21. Only the plot uses the notebook labels.
    dates = pd.DatetimeIndex(rows["Date"].iloc[HORIZON:])
    figure_dates = dates.append(pd.bdate_range("2021-07-20", periods=HORIZON))
    target_dates = dates.append(pd.bdate_range("2021-07-21", periods=HORIZON))
    p = predictions.astype(np.float64)
    return pd.DataFrame({
        "Origin": rows["Date"],
        "TargetDate": target_dates,
        "FigureDate": figure_dates,
        "Actual": rows["Close"].shift(-HORIZON),
        "Prediction": p,
        "NoChange": rows["Close"],
        "Lower": p * (1 - ratio),
        "Upper": p * (1 + ratio),
    })


def band_coverage(results):
    """Count actual closes inside Eq. 7, excluding the seven unknown targets."""
    known = results.dropna(subset=["Actual"])
    inside = known["Actual"].between(known["Lower"], known["Upper"])
    counts = []
    for period, hits in (("all", inside), ("last_200", inside.tail(200))):
        counts.append((period, hits.sum(), len(hits), hits.mean()))
    return pd.DataFrame(counts, columns=["period", "inside", "total", "fraction"])


def plot_figures(rows, results, directory):
    os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, ax, dates, number):
        ax.set_title("XYZ stock prices over time (IDR)")
        ax.set_xticks(dates.iloc[::10])
        ax.tick_params(axis="x", labelrotation=45, labelsize=8)
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory / f"fig{number}.png", dpi=160)
        plt.close(fig)

    recent = rows.tail(100)
    for number, window in [(7, 7), (8, 30)]:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(recent["Date"], recent["Close"], label="Close", linewidth=1)
        for name in ("SMA", "EMA", "SMMA", "LWMA"):
            ax.plot(recent["Date"], recent[f"{name}_{window}"],
                    label=f"{name} {window} days", linewidth=1)
        save(fig, ax, recent["Date"], number)

    recent = results.tail(200 + HORIZON)
    dates = recent["FigureDate"]
    for number in (9, 10):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(dates, recent["Actual"], label="Actual", linewidth=1)
        ax.plot(dates, recent["Prediction"], label="Predicted 7 sessions earlier", linewidth=1)
        if number == 10:
            ax.fill_between(dates.to_numpy(), recent["Lower"].to_numpy(), recent["Upper"].to_numpy(),
                            color="orange", alpha=0.25, label="WAPE tolerance (MEMPR)")
        save(fig, ax, dates, number)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", choices=["replay", "train", "grid"], default="replay")
    parser.add_argument("--csv", type=Path, help="local XYZ history with Date and OHLCV columns")
    parser.add_argument("--seed", type=int, default=2021, help="training seed (original seed unknown)")
    args = parser.parse_args()
    directory = OUTPUT / args.mode
    directory.mkdir(parents=True, exist_ok=True)

    history = load_history(args.csv)
    rows, x, y = prepare(history)
    if args.csv is None and not (OUTPUT / CACHE_NAME).exists():
        history.to_csv(OUTPUT / CACHE_NAME, index=False)
    print(f"XYZ {START} to {END} | {len(history)} prices, {len(rows)} inputs, {len(y)} pairs")
    if args.mode == "replay":
        print(f"Replaying {ARCHIVE.name} (no training)")
        # Each CSV decimal was written from a float32 network output.
        predictions = pd.read_csv(ARCHIVE)["Close"].to_numpy(dtype=np.float32)
    else:
        configs = GRID if args.mode == "grid" else [PUBLISHED]
        predictions = train(x, y, configs, args.seed, directory)

    save_results(rows, y, predictions, args.mode, directory)


def save_results(rows, y, predictions, mode, directory):
    metrics = evaluate(y, predictions)
    reference = {"RMSE": 657.1796077435799, "R2": 0.9955108642032026,
                 "MAE": 350.7431643377594, "MAPE": 0.033498239976073485, "MEMPR": 0.0292}
    if mode == "replay":
        for name, expected in reference.items():
            tolerance = 0.00005 if name == "MEMPR" else 1e-10
            if not np.isclose(metrics[name], expected, rtol=0, atol=tolerance):
                raise ValueError(f"Archive mismatch for {name}: {metrics[name]} vs {expected}")
    results = prediction_frame(rows, predictions, metrics["WAPE"])
    baseline = evaluate(y, results["NoChange"])
    coverage = band_coverage(results)
    report = pd.DataFrame({mode: metrics, "paper": reference, "no_change": baseline}).reindex(metrics.keys())
    print("Full-series metrics include training rows. MAPE and WAPE are fractions.")
    print("WAPE and the paper's MEMPR are the same ratio for these positive prices.")
    print("The no-change comparison and band coverage are post-publication checks.")
    print(report.to_string(float_format=str, na_rep="--"))
    print(coverage.to_string(index=False))
    report.to_csv(directory / "metrics.csv", index_label="metric")
    coverage.to_csv(directory / "coverage.csv", index=False)
    results.to_csv(directory / "predictions.csv", index=False)
    plot_figures(rows, results, directory)
    print("Seven unscored forecasts in pre-split IDR")
    print(results.tail(HORIZON).drop(columns="Actual").to_string(index=False))
    print(f"Saved results to {directory}")


if __name__ == "__main__":
    main()
