import unittest

import numpy as np
import pandas as pd

from research.evaluation import (
    FEATURES, add_features, chronological_split, evaluate, label_data, synthetic_ohlcv,
)


class EvaluationTests(unittest.TestCase):
    def test_fixture_reproducibility_and_bounds(self):
        bars = synthetic_ohlcv(200)
        pd.testing.assert_frame_equal(bars, synthetic_ohlcv(200))
        self.assertTrue((bars.high >= bars[["open", "close"]].max(axis=1)).all())
        self.assertTrue((bars.low <= bars[["open", "close"]].min(axis=1)).all())

    def test_features_do_not_look_forward(self):
        bars = synthetic_ohlcv(300)
        original = add_features(bars)
        changed = bars.copy()
        changed.iloc[200:, :4] *= 2
        revised = add_features(changed)
        pd.testing.assert_frame_equal(original[FEATURES].iloc[:200], revised[FEATURES].iloc[:200])

    def test_labels_and_missing_future(self):
        bars = synthetic_ohlcv(105)
        df = add_features(bars)
        df.loc[df.index[99:105], "close"] = [100, 100, 100, 103, 97, 102]
        labeled = label_data(df)
        self.assertEqual(labeled.target.tolist(), [2, 0, 1])
        self.assertEqual(labeled.label_end.iloc[-1], bars.index[-1])
        self.assertNotIn(bars.index[-1], labeled.index)

    def test_purge_at_both_boundaries(self):
        data = label_data(add_features(synthetic_ohlcv()))
        train, validation, test = chronological_split(data)
        self.assertLess(train.label_end.max(), validation.index.min())
        self.assertLess(validation.label_end.max(), test.index.min())
        self.assertEqual(len(data) - sum(map(len, (train, validation, test))), 6)

    def test_invalid_input_rejected(self):
        bars = synthetic_ohlcv(200)
        with self.assertRaises(ValueError):
            add_features(bars.iloc[::-1])
        bars.iloc[0, 0] = np.nan
        with self.assertRaises(ValueError):
            add_features(bars)
        with self.assertRaises(ValueError):
            chronological_split(label_data(add_features(synthetic_ohlcv(100))))

    def test_evaluation_metrics_and_counts(self):
        result = evaluate()
        for model in result["metrics"].values():
            for fold in ("validation", "test"):
                metrics = model[fold]
                matrix = np.array(metrics["confusion_matrix"])
                self.assertEqual(matrix.sum(), result["splits"][fold]["rows"])
                self.assertEqual(matrix.sum(axis=1).tolist(), result["splits"][fold]["class_counts"])
                self.assertAlmostEqual(metrics["accuracy"], np.trace(matrix) / matrix.sum())
                self.assertTrue(0 <= metrics["macro_f1"] <= 1)
        self.assertEqual(result, evaluate())


if __name__ == "__main__":
    unittest.main()
