import unittest

import numpy as np
from fastapi.testclient import TestClient

from backend import main


class LabViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(main.app)
        source = ["x,y,z,plan,target"]
        source.extend(f"{i},{i % 7},{i % 13},plan-{i % 3},{i + 3 * (i % 7)}" for i in range(120))
        response = cls.client.post("/api/dataset/upload", files={
            "file": ("regression.csv", "\n".join(source), "text/csv"),
        })
        assert response.status_code == 200, response.text
        response = cls.client.post("/api/train", json={
            "target": "target", "task": "regression", "iterations": 24, "depth": 4,
        })
        assert response.status_code == 200, response.text
        cls.result = response.json()

    def get(self, path, **params):
        response = self.client.get(path, params=params)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_grid_cell_matches_direct_prediction(self):
        grid = self.get("/api/lab/geometry", x="x", y="y", anchor=5, stage=3)
        self.assertEqual(len(grid["values"]), 41 ** 2)
        points = main.model_input(main.active_workspace.get().frame.iloc[[4]])
        self.assertEqual(grid["fixed"]["plan"], points.iloc[0]["plan"])
        index = 113
        points["x"] = grid["coordinates"][0][index]
        points["y"] = grid["coordinates"][1][index]
        direct = main.active_workspace.get().model.predict(main.make_pool(points), ntree_end=3)[0]
        self.assertAlmostEqual(grid["values"][index], direct)

    def test_replay_and_shap_match_raw_output(self):
        row_id = 109
        replay = self.get("/api/lab/replay", row=row_id)
        recorded = self.get("/api/lab/predict-row", row=row_id)
        raw = main.active_workspace.get().model.predict(main.make_pool(main.model_input(main.active_workspace.get().frame.iloc[[row_id - 1]])),
                                 prediction_type="RawFormulaVal")[0]
        self.assertAlmostEqual(replay["scores"][-1], raw)
        self.assertAlmostEqual(replay["scores"][0] + sum(replay["contributions"]), raw)
        self.assertAlmostEqual(recorded["base_value"] + sum(value["shap_value"] for value in recorded["contributions"]), raw)
        self.assertEqual(recorded["input"]["x"], row_id - 1)

    def test_tree_membership_and_held_out_scatter(self):
        tree = self.get("/api/lab/tree", tree=1, row=17)
        native = main.active_workspace.get().model.calc_leaf_indexes(main.make_pool(main.model_input(main.active_workspace.get().frame.iloc[[16]])),
                                             ntree_start=0, ntree_end=1)
        self.assertEqual(tree["leaf"], native[0, 0])
        self.assertEqual(sum(tree["counts"]), tree["rows"])
        self.assertEqual(len(tree["values"]), 2 ** len(tree["splits"]))
        points = self.get("/api/lab/geometry", x="x", y="y", z="z", mode="points")
        np.testing.assert_allclose(np.array(points["actual"]) - np.array(points["values"]), points["error"])
        self.assertEqual(set(points["rows"]), set(self.result["validation_rows"]))

    def test_pca_exposes_variance_and_loadings(self):
        result = self.get("/api/lab/projection", method="PCA")
        self.assertEqual(len(result["axes"]), 3)
        self.assertEqual(len(result["loadings"]), 3)
        self.assertAlmostEqual(sum(result["variance"]), 1.0)
