"""Offline checks for the paper experiment. No live quotes or training required."""

import os
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

import paper_experiment as paper


class HistoryTest(unittest.TestCase):
    def test_no_download_without_private_input(self):
        with TemporaryDirectory() as folder, patch.object(paper, "OUTPUT", Path(folder)), \
                patch.dict(os.environ, {"PAPER_TICKER": ""}), patch.object(paper, "urlopen") as fetch:
            with self.assertRaisesRegex(SystemExit, "--csv.*PAPER_TICKER"):
                paper.load_history()
            fetch.assert_not_called()

    def test_provider_error_does_not_print_ticker_or_save_raw_response(self):
        response = BytesIO(b'{"chart":{"error":"unknown PRIVATE","result":null}}')
        with TemporaryDirectory() as folder, patch.object(paper, "OUTPUT", Path(folder)), \
                patch.dict(os.environ, {"PAPER_TICKER": "PRIVATE"}), \
                patch.object(paper, "urlopen", return_value=response) as fetch:
            with self.assertRaises(ValueError) as error:
                paper.load_history()
            self.assertIn("/PRIVATE?", fetch.call_args[0][0].full_url)
            self.assertNotIn("PRIVATE", str(error.exception))
            self.assertEqual(list(Path(folder).iterdir()), [])


class ErrorMetricsTest(unittest.TestCase):
    def test_positive_prices_give_mempr_and_wape_but_different_mape(self):
        actual = np.array([100.0, 200.0])
        predictions = np.array([90.0, 230.0] + [1e6] * 7)
        scores = paper.evaluate(actual, predictions)
        self.assertAlmostEqual(scores["WAPE"], 40 / 300)
        self.assertAlmostEqual(scores["MEMPR"], scores["MAE"] / actual.mean())
        self.assertEqual(scores["WAPE"], scores["MEMPR"])
        self.assertAlmostEqual(scores["MAPE"], 0.125)
        self.assertAlmostEqual(scores["RMSE"], np.sqrt(500))
        self.assertAlmostEqual(scores["R2"], 0.8)

    def test_wape_uses_absolute_actuals_and_allows_individual_zeros(self):
        self.assertAlmostEqual(paper.wape([-10, 0, 10], [-8, 1, 7]), 6 / 20)

    def test_invalid_or_undefined_wape(self):
        for actual, predicted in [([0, 0], [1, 2]), ([1], [1, 2]), ([1], [np.nan]), ([], [])]:
            with self.subTest(actual=actual, predicted=predicted), self.assertRaises(ValueError):
                paper.wape(actual, predicted)

    def test_misaligned_forecasts_fail(self):
        with self.assertRaises(ValueError):
            paper.evaluate(np.array([100.0, 200.0]), np.ones(8))


class ExperimentTest(unittest.TestCase):
    def test_shift_and_bounds(self):
        close = np.arange(1.0, 4250.0)
        history = pd.DataFrame({
            "Date": pd.bdate_range(end=paper.END, periods=len(close)),
            "High": close + 1, "Low": close - 1, "Open": close,
            "Close": close, "Volume": close * 10,
        })
        rows, x, y = paper.prepare(history)
        self.assertEqual(x.shape, (4220, 12))
        self.assertAlmostEqual(rows.loc[0, "SMA_7"], 27)
        self.assertAlmostEqual(rows.loc[0, "SMA_30"], 15.5)
        np.testing.assert_array_equal(y, close[36:])
        np.testing.assert_allclose(x[:-7].min(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(x[:-7].max(axis=0), 1)
        frame = paper.prediction_frame(rows, np.full(len(x), 100.0), 0.05)
        np.testing.assert_array_equal(frame.Origin, history.Date.iloc[29:])
        np.testing.assert_array_equal(frame.NoChange, close[29:])
        self.assertAlmostEqual(paper.evaluate(y, frame.NoChange)["MAE"], 7)
        np.testing.assert_array_equal(frame.TargetDate.iloc[:-7], history.Date.iloc[36:])
        np.testing.assert_array_equal(frame.Actual.iloc[:-7], y)
        self.assertTrue(frame.Actual.tail(7).isna().all())
        self.assertEqual(str(frame.TargetDate.iloc[-1].date()), "2021-07-29")
        self.assertEqual(str(frame.FigureDate.iloc[-1].date()), "2021-07-28")
        np.testing.assert_allclose(frame.Lower, 95)
        np.testing.assert_allclose(frame.Upper, 105)
        coverage = paper.band_coverage(frame)
        self.assertEqual(coverage["total"].tolist(), [4213, 200])
        self.assertEqual(coverage["inside"].tolist(), [11, 0])

    def test_grid_and_archived_predictions(self):
        self.assertEqual(len(set(paper.GRID)), 135)
        self.assertIn((1000, 2, 0.0001, 100), paper.GRID)
        archive = pd.read_csv(paper.ARCHIVE)
        self.assertEqual(archive.shape, (4220, 1))
        np.testing.assert_allclose(archive.Close.tail(7), [
            30826.271, 31087.092, 31134.332, 30813.271, 30907.960, 31163.990, 30988.518
        ], rtol=0, atol=0.001)


if __name__ == "__main__":
    unittest.main()
