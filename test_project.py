"""Quick checks on small made-up data. Run: python -m unittest"""
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from check_data import largest_correlation
from real_data import CATEGORICAL, COLUMNS, NUMERIC, build, clean


class HeartTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.df = pd.DataFrame(rng.integers(0, 3, (60, len(COLUMNS))).astype(float), columns=COLUMNS)

    def test_zero_cholesterol_is_missing_and_diagnosis_is_binary(self):
        out = clean(self.df)
        self.assertFalse((out["chol"] == 0).any())
        self.assertEqual(set(out["disease"]), {0, 1})
        self.assertTrue((out["disease"] == (self.df["num"] > 0)).all())

    def test_model_works_when_a_hospital_lacks_a_column(self):
        train = clean(self.df)
        model = build(LogisticRegression()).fit(train[NUMERIC + CATEGORICAL], train["disease"])
        other = train.assign(chol=np.nan)
        self.assertTrue(np.isfinite(model.predict_proba(other[NUMERIC + CATEGORICAL])).all())

    def test_largest_correlation_ignores_the_diagonal(self):
        df = pd.DataFrame({"a": [0, 0, 1, 1], "b": [0, 1, 0, 1]})
        self.assertAlmostEqual(largest_correlation(df), 0)


if __name__ == "__main__":
    unittest.main()
