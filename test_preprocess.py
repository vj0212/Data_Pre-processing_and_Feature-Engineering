import unittest
import numpy as np
import pandas as pd
from preprocess import ROOT, DATASETS, analyze, build_transformer, features


class Preparation(unittest.TestCase):
    def test_target_and_id_exclusion(self):
        for name, (filename, label, exclude, _) in DATASETS.items():
            df = pd.read_csv(ROOT / filename, nrows=50)
            x, y = features(df, name)
            self.assertTrue(set(x).isdisjoint([label, *exclude]))
            self.assertTrue(y.equals(df[label]))
            if name == "applications":
                np.testing.assert_allclose(x.age_years, -df.DAYS_BIRTH / 365.25)

    def test_sentinel(self):
        df = pd.read_csv(ROOT / DATASETS["applications"][0], nrows=2)
        df["DAYS_EMPLOYED"] = [365243, -60]
        x, _ = features(df, "applications")
        self.assertTrue(pd.isna(x.iloc[0].DAYS_EMPLOYED))
        self.assertEqual(x.iloc[1].DAYS_EMPLOYED, -60)
        self.assertEqual(x.employment_days_unknown.tolist(), [1, 0])

    def test_unseen_and_missing_categories(self):
        df = pd.DataFrame({"x": [1., 3., np.nan], "kind": ["x", "y", "y"]})
        prep = build_transformer(df)
        train = prep.fit_transform(df)
        valid = prep.transform(pd.DataFrame({"x": [np.nan, 200.], "kind": ["new", np.nan]}))
        self.assertEqual(train.shape[1], valid.shape[1])
        self.assertTrue(np.all(np.isfinite(valid)))
        self.assertAlmostEqual(valid[0, 0], 0.)
        self.assertTrue(np.all(valid[0, 1:] == 0))

    def test_unscaled_summary(self):
        df = pd.read_csv(ROOT / "titanic.csv")
        report, _, _, _ = analyze(df, "titanic")
        self.assertAlmostEqual(report["survival_fraction"], 342 / 891)
        self.assertEqual(report["age_observations"], 714)
        self.assertAlmostEqual(report["mean_age_years"], df.Age.mean(), places=3)
        self.assertEqual(report["train"] + report["validation"], len(df))


if __name__ == "__main__":
    unittest.main()
