import unittest
import pandas as pd
import numpy as np
from pathlib import Path
from space_titanic import TitanicModel
from sklearn.model_selection import train_test_split

class TestTitanicModel(unittest.TestCase):

    def test_preprocess(self):
        model = TitanicModel("spaceship-titanic")
        data = pd.DataFrame({
            'A': [10, None, 30],
            'B': [5, None, 15]
        })
        data = model.preprocess(data)
        self.assertEqual(data.isnull().sum().sum(), 0)

    def test_load_data(self):
        model = TitanicModel("spaceship-titanic")
        self.assertTrue((model.download_path / "train.csv").exists())
        model.load_data()
        self.assertIsNotNone(model.train_data)

    def test_visualize_data(self):
        self.assertTrue(Path("missing.png").exists())

    def test_visualize_correlation(self):
        self.assertTrue(Path("correlation.png").exists())

    def test_visualize_training_process(self):
        self.assertTrue(Path("training_knn.png").exists())

    def test_encode(self):
        model = TitanicModel("spaceship-titanic")
        df = pd.DataFrame({
            "A": ["yes", "no", "maybe"],
            "B": [1, 2, 3]
        })
        model.encode(df)
        self.assertTrue("A" not in df.select_dtypes(include="object"))

    def test_create_submission_file(self):
        model = TitanicModel("spaceship-titanic")
        preds = pd.Series([1, 0, 1])
        ids = pd.Series(["A", "B", "C"])
        model.create_submission_file(preds, ids)
        self.assertTrue(Path("submission.csv").exists())

    def test_download_dataset(self):
        model = TitanicModel("spaceship-titanic")
        model.download_dataset()
        self.assertTrue((model.download_path / "train.csv").exists())
        self.assertTrue((model.download_path / "test.csv").exists())

    def test_train_model(self):
        model = TitanicModel("spaceship-titanic")
        df = pd.DataFrame({
            "X1": range(1, 20),
            "X2": range(20, 1, -1),
            "y": [1 if i % 2 == 0 else 0 for i in range(1, 20)]
        })
        X_train, X_val, y_train, y_val = train_test_split(df[["X1", "X2"]], df["y"], test_size=0.2)
        model.train_model(X_train, y_train, X_val, y_val)
        self.assertIsNotNone(model.best_model)
        self.assertGreater(model.best_score, 0)

if __name__ == "__main__":
    unittest.main()
