import unittest
import numpy as np

from risk_utils import risk_category


class TestRiskCategory(unittest.TestCase):

    def test_risk_classification(self):
        probabilities = np.array([0.20, 0.30, 0.45, 0.60, 0.85])

        result = risk_category(probabilities, 0.60)

        expected = ["Low", "Medium", "Medium", "High", "High"]

        self.assertEqual(result.tolist(), expected)

    def test_custom_threshold(self):
        probabilities = np.array([0.20, 0.40, 0.70, 0.80])

        result = risk_category(probabilities, 0.80)

        expected = ["Low", "Medium", "Medium", "High"]

        self.assertEqual(result.tolist(), expected)


if __name__ == "__main__":
    unittest.main()