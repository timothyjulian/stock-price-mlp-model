# Reproducing the July 2021 experiment

The [paper](https://doi.org/10.1016/j.procs.2023.10.601) labels the stock XYZ. The original notebook records 4,249 rows through July 19, 2021. Its first and last predictions agree with the [July 19 archive](../predict/xyz-2021-07-19.csv).

## Reconstructing the data

The script reads the file passed to `--csv` first. Without that option it looks for `out/paper/XYZ-2021-07-19.csv`. If neither is available, the script requires the original symbol in the local `PAPER_TICKER` environment variable. It sends that symbol to Yahoo Finance and saves only the verified date and price/volume columns. The public alias XYZ cannot be used to download this series.

The script sorts dates, selects June 8, 2004 through July 19, 2021 inclusive, drops incomplete records and discards adjusted close. It keeps zero-volume rows, as the original notebook did. When the first and last closes are 177.5 and 6,005 IDR, the script multiplies prices by five and divides volume by five to restore the paper’s units after a later stock split.

The newer history contains 4,250 observations. The notebook prints the date at every hundredth row. The first discrepancy lies between rows 3,700 and 3,800. The close mean in Figure 6 implies a total of 50,675,175 IDR. For the 4,213 shifted targets, Table 2 implies a variance of $\mathrm{RMSE}^2/(1-R^2)$. Together, these constrain the differences in the sum and sum of squares of the closes.

| Inferred difference | Treatment in the reconstructed sample |
| --- | --- |
| June 19, 2019 | Omit the extra observation with close 29,700. |
| April 23, 2013 | Replace a zero-volume row showing 10,900 in all price fields with high 10,800, low 10,700, open 10,800 and close 10,750. |

These are reconstruction assumptions. They explain the excess close sum of 29,850 and the excess sum of squared closes of 885,337,500. They also recover all 43 notebook date checkpoints and its count of 2,481 correct directions. The code checks the incoming values before applying either change in memory. It leaves source files untouched. Because Table 2 informed the inference, agreement with Table 2 is partly a consistency check.

The reconstructed CSV is `out/paper/XYZ-2021-07-19.csv`. For offline use, pass a CSV with ISO dates in `Date` and numeric `High`, `Low`, `Open`, `Close` and `Volume` fields. `Adj Close` is optional. The script checks the date range, row count and Figure 6 means before pairing any positional predictions. A change in the provider’s history can cause the check to fail. Keep a local copy of the verified CSV.

## Inputs and targets

| Stage | Rows | What each row represents |
| --- | ---: | --- |
| Clean prices | 4,249 | High, low, open, close and volume |
| Indicator inputs | 4,220 | Drop 29 rows while the 30-session windows fill |
| Labeled examples | 4,213 | Features at $t$ paired with close at $t+7$ |
| Forecasts without targets | 7 | The final seven feature dates |

[TechnicalIndicators](../technical_indicators.py) calculates SMA, EMA, SMMA and LWMA for windows of 7 and 30. The notebook’s 13 numeric columns comprise **12 inputs and one target**. The network sees high, low, open, volume and eight moving averages. The current close enters through those averages. The first feature row is July 19, 2004 and its target is July 28, 2004.

The original training code passed unscaled closes to the model. The reconstruction keeps targets in IDR and fits a single min–max transform on all labeled inputs before the split. Its extrema match those of the full input series for this sample. This lets validation information enter preprocessing. The model selection score should be interpreted with this limitation in mind.

## Training and scoring

- The original environment used Python 3.7.2, TensorFlow 2.3.0 and Keras 2.4.0. The public setup targets Python 3.12. A separate CPU run using Python 3.8.20, TensorFlow 2.3.0, NumPy 1.18.5, pandas 1.2.3, scikit-learn 0.24.1, matplotlib 3.3.4 and protobuf 3.15.8 was used to check the historical configuration.
- The reconstructed network uses He uniform weights and biases as specified in Table 1. The older saved network used Glorot kernels on the first and last layers. Its first prediction on the reconstructed inputs was about 194 IDR, compared with 998 IDR in the archive.
- The batch size of 10 and chronological 80/20 split come from the project code. Keras shuffles only the 3,370 training examples. The final 843 examples supply validation data. The loss is batch RMSE. The grid ranks configurations by RMSE calculated over the entire validation segment after training. The paper does not specify the ranking rule in detail.
- The replay restores the archived CSV values to their original float32 precision before calculating metrics in float64. No model training takes place during replay. The final seven forecasts never enter the metrics, baseline comparison or coverage counts.
- The no-change forecast uses each origin’s closing price. Coverage counts use the inclusive interval $\hat y (1 \pm \mathrm{WAPE})$ with the full-precision ratio. The final 200 means the final 200 observed targets.

### Checks on the reconstruction

Both CPU environments reproduced the archived Table 2 values. Fresh 100-epoch fits with seed 2021 produced the following results on the same reconstructed data. These runs took place after publication.

| Python | TensorFlow | Full-series RMSE (IDR) | Full-series R² | Validation RMSE (IDR) |
| --- | --- | ---: | ---: | ---: |
| 3.8.20 | 2.3.0 | 633.79 | 0.995825 | 1,272.16 |
| 3.12.14 | 2.22.1 | 680.08 | 0.995193 | 1,385.28 |

Reloading each model with its matching TensorFlow version and `compile=False` reproduced all 4,220 outputs. A reduced grid run verified selection and saving with two Table 1 candidates. The full search has not been rerun.

## Reading the output

Each run writes to its own mode directory under `out/paper/`. Repeating a mode replaces its generated results.

| File | Contents |
| --- | --- |
| `metrics.csv` | Calculated scores, article reference values and the later no-change comparison. WAPE and MEMPR are aliases here. |
| `coverage.csv` | Counts and fractions inside the band for all labeled rows and the final 200. |
| `predictions.csv` | Origin, target and figure dates, actual close, forecast, no-change prediction and bounds. |
| `fig7.png`, `fig8.png` | Last 100 prices and moving averages for each window. |
| `fig9.png`, `fig10.png` | Last 200 actual prices and 207 forecasts, without and with the band. |
| `trials.csv`, `model.h5` | Training and grid runs only. Trial settings, validation RMSE and the best inference model. |

For the seven unobserved targets, `FigureDate` reproduces the notebook’s July 20–28 labels. `TargetDate` uses July 21–29, the next seven observed Yahoo sessions. No prices after the cutoff are used as inputs or scored targets.

See the [installation and replay instructions](../README.md#reproduce-the-published-results).
