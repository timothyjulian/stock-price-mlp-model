# Contributing

For a reproduction issue, include the command, Python version, dependency versions, operating system, and whether the input came from Yahoo, the cache, or an offline CSV. Include the row counts and the first failing check. Use XYZ for the stock in code, plots and reports. Remove the ticker, local paths, account details and raw provider data before sharing files or logs.

## Checking a change

Install the [replay requirements](requirements.txt) in a Python 3.12 environment. The offline tests use synthetic prices and the small archived prediction file. They run without TensorFlow or a network connection after installation.

```sh
python -m unittest discover -s tests -v
python paper_experiment.py replay --csv path/to/history.csv
```

The second command requires your own copy of the study data. If data has changed, compare dates and statistics against the [reproduction notes](docs/reproduction.md). Document any new assumptions and their evidence.

Keep the July archive intact. Add tests for changes to indicators, the forecast horizon, scoring or date alignment. For a training change, install [the training requirements](requirements-train.txt), report the seed and validation scores, and describe any change to the split or scaling.

Keep later benchmarks clearly separate from the article’s results. Cite related work and indicate which observations were available at each forecast date. Submit code and tests without virtual environments, downloaded quotes, trained weights or generated output folders.
