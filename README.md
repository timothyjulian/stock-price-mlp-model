# Stock price prediction with a multilayer perceptron

This repository reconstructs the XYZ experiment from [*Stock Price Prediction Model Using Deep Learning Optimization Based on Technical Analysis Indicators*](https://doi.org/10.1016/j.procs.2023.10.601), published in *Procedia Computer Science* 227 (2023), pp. 939–947.

[`paper_experiment.py`](paper_experiment.py) predicts a single closing price seven trading sessions ahead. It can replay the July 2021 predictions, train the model described in the paper, or search the 135 configurations in Table 1.

## Reproduce the published results

Use Python 3.12. From the repository root, create a virtual environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux or macOS.

```sh
python -m pip install -r requirements.txt
python paper_experiment.py
```

The first run downloads [XYZ history from Yahoo Finance](https://finance.yahoo.com/quote/XYZ/history/). It reconstructs the 2021 price series, reads the [archived predictions](predict/xyz-2021-07-19.csv), and checks the calculated metrics against the paper. Replay needs no TensorFlow installation.

Open `out/paper/replay/` for Figures 7–10, dated predictions, metrics and band coverage. The seven forecasts beyond July 19, 2021 have no actuals in the experiment and are excluded from scoring. To rerun offline, keep the cached history or supply a saved copy.

```sh
python paper_experiment.py replay --csv out/paper/XYZ-2021-07-19.csv
```

### Archived results

| Metric | Recalculated from 4,213 labeled pairs |
| --- | ---: |
| RMSE | 657.179608 IDR |
| R² | 0.9955108642 |
| MAE | 350.743164 IDR |
| MAPE | 3.349824% |
| MEMPR (WAPE) | 2.917894% |

These are **full-series scores that include training observations**. The repository contains the July predictions, but the saved XYZ weights yield different predictions and the original raw download is missing. Two historical data differences were inferred using published statistics, so the exact match checks the reconstruction and does not independently validate the model. [Reproduction notes](docs/reproduction.md) explain the data changes, dates, training split and assumptions.

![Reconstructed Figure 10. Actual closes in blue, seven-session forecasts in orange, and the shaded WAPE band.](docs/figure-10.png)

*Figure 10, reconstructed from the July 2021 predictions. The orange line extends seven forecasts past the last observed close. The [retrospective](#what-i-learned-after-publication) checks the band against the actual prices.*

## Train a new model

```sh
python -m pip install -r requirements-train.txt
python paper_experiment.py train --seed 2021
```

Training uses two hidden layers of 1,000 ReLU units, SGD with momentum 0.8, a learning rate of 0.0001 and 100 epochs. The original seed is unknown. Fresh results can vary with initialization, hardware and library versions. The model, trial scores and charts go to `out/paper/train/`, separately from the replay.

For the full Table 1 search, run `python paper_experiment.py grid --seed 2021`. This fits 135 models and can take hours. It selects the lowest validation RMSE and writes results to `out/paper/grid/`.

## What I learned after publication

*Timothy Julian, reflecting on the 2023 paper. The following observations and comparisons are my own.*

When I revisited our paper, I learned that two ideas I had arrived at independently already had established names.

**Direct seven-step-ahead forecasting.** What we called *day shifting* pairs features at time $t$ with one target, the close at $t+7$. The last seven points on the chart come from seven different forecast dates. Each uses the same horizon. [Ben Taieb and Hyndman (2012), §2.2](https://www.monash.edu/business/econometrics-and-business-statistics/research/publications/ebs/wp19-12.pdf#page=7) describe the direct strategy.

**Weighted absolute percentage error (WAPE).** Our mean error to mean price ratio (MEMPR) is the MAD/Mean ratio discussed by [Kolassa and Schütz (2007)](https://ideas.repec.org/a/for/ijafaa/y2007i6p40-43.html). Dividing MAE by mean actual price cancels both factors of $1/n$. For these positive prices, $|y_i|=y_i$, so Equation 6 equals [WAPE](https://robjhyndman.com/hyndsight/wape.html).

$$
\mathrm{MEMPR}
= \frac{\frac{1}{n}\sum_i |y_i-\hat y_i|}{\frac{1}{n}\sum_i y_i}
= \frac{\sum_i |y_i-\hat y_i|}{\sum_i |y_i|}
= \mathrm{WAPE}.
$$

For signed data the denominators can differ. WAPE is undefined when every actual is zero. The code returns fractions, so the paper’s rounded 0.0292 means 2.92%.

**A benchmark changed how I read the result.** I compared our archived predictions with carrying the current close forward, $\hat y_{t+7}=y_t$. I used the same 4,213 reconstructed pairs for both methods.

| Later comparison | R² | RMSE (IDR) | MAE (IDR) |
| --- | ---: | ---: | ---: |
| Archived MLP | 0.995511 | 657.18 | 350.74 |
| No change | 0.996217 | 603.25 | 331.63 |

The no-change forecast had lower error. I also checked the shaded band in Figure 10. Using the unrounded ratio, it contained **2,475 of 4,213** actual closes (58.75%) and **97 of the final 200** (48.5%). I now read that band as a visual guide to historical error. It has no guaranteed prediction coverage.

I see the contribution as a case study of this combination of indicators and a neural network on XYZ. These later checks include training observations. They establish neither independent test accuracy nor future performance. For a new evaluation, I would fit the scaler and model only on data available at each forecast date and compare chronological out-of-sample forecasts against the no-change baseline.

## Citation and contributions

Timothy Julian, Theodorus Devrison, Varian Anora and Kristien Margi Suryaningrum (2023). [Stock Price Prediction Model Using Deep Learning Optimization Based on Technical Analysis Indicators](https://doi.org/10.1016/j.procs.2023.10.601). *Procedia Computer Science*, 227, 939–947. See [CITATION.cff](CITATION.cff) for machine-readable metadata.

Run `python -m unittest discover -s tests -v` for the offline checks. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to report a reproduction issue or propose a change.

The source code uses the [BSD 3-Clause License](LICENSE). The [article](https://www.sciencedirect.com/science/article/pii/S1877050923017684) has its own CC BY-NC-ND 4.0 license. Yahoo Finance data is downloaded locally and remains subject to the provider’s terms.
