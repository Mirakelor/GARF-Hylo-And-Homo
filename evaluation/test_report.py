"""CPU regression tests for the scene and part reductions."""

import unittest

import numpy as np

from report import aggregate, score


def example(count, offset):
    return {
        "name": "example",
        "num_parts": count,
        "gt_trans_rots": [[0, 0, 0, 1, 0, 0, 0]] * count,
        "pred_trans_rots": [[[offset, 0, 0, -1, 0, 0, 0]] * count],
        "part_acc": 1,
        "rmse_r": 0,
        "rmse_t": 0,
        "shape_cd": 0,
    }


class ReportTest(unittest.TestCase):
    def test_foreign_and_sign(self):
        scene = example(3, 0)
        scene.update(redundant_pieces="extra", shape_cd_all=1)
        scene["pred_trans_rots"][0][-1] = [8, 0, 0, 0, 1, 0, 0]
        row, angles, distances = score(scene)
        self.assertEqual(row["parts"], 2)
        self.assertEqual(row["shape_cd_all"], 1)
        np.testing.assert_array_equal(angles, [0, 0])
        np.testing.assert_array_equal(distances, [0, 0])

    def test_weighting(self):
        result = aggregate("all", [score(example(2, 0)), score(example(6, 2))])
        self.assertAlmostEqual(result["translation_scene_rms"], np.sqrt(2))
        self.assertAlmostEqual(result["translation_part_rms"], np.sqrt(3))

    def test_rotation(self):
        scene = example(2, 0)
        scene["pred_trans_rots"][-1][0] = [0, 0, 0, 0, 1, 0, 0]
        self.assertAlmostEqual(score(scene)[0]["geodesic_mean_deg"], 90)

    def test_truncated_prediction(self):
        scene = example(2, 0)
        scene["pred_trans_rots"][-1].pop()
        with self.assertRaises(ValueError):
            score(scene)


if __name__ == "__main__":
    unittest.main()
