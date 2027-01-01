"""Independent checks of the comparison and its boundary cases."""

import unittest

from . import review


class ReviewTests(unittest.TestCase):
    def test_weighted_gain(self):
        items = review.calculate()
        counts = [123, 123, 123, 123, 122]
        self.assertTrue(all(x.value > 0 for x in items))
        self.assertAlmostEqual(
            sum(x.value * n for x, n in zip(items, counts)) / 614, 0.064, places=4
        )

    def test_fold_mismatch(self):
        data = review.read(review.SOURCE)
        data[-1]["observed"] = "0"
        with self.assertRaises(ValueError):
            review.reductions(data)
