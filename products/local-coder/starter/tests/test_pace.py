import unittest

from pacekit.pace import minutes_per_km


class PaceTests(unittest.TestCase):
    def test_five_kilometres(self):
        self.assertEqual(minutes_per_km(25, 5), 5)

    def test_invalid_distance(self):
        for distance in (0, -1):
            with self.subTest(distance=distance), self.assertRaises(ValueError):
                minutes_per_km(25, distance)
