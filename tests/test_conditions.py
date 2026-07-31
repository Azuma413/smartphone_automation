import unittest

from conditions import evaluate


class ConditionTests(unittest.TestCase):
    def test_eris_route_accepts_talhand(self):
        result = evaluate({"eris", "talhand", "swimsuit_sylphiette"})
        self.assertTrue(result.success)
        self.assertEqual(result.route, "eris")

    def test_eris_route_accepts_rudeus(self):
        self.assertTrue(evaluate({"eris", "rudeus", "swimsuit_sylphiette"}).success)

    def test_eris_alone_is_not_enough(self):
        result = evaluate({"eris"})
        self.assertFalse(result.success)
        self.assertIn("swimsuit_sylphiette", result.missing)
        self.assertIn("talhand_or_rudeus", result.missing)

    def test_ghislaine_route(self):
        result = evaluate({"ghislaine", "elinalise", "swimsuit_sylphiette"})
        self.assertTrue(result.success)
        self.assertEqual(result.route, "ghislaine")

    def test_sara_route(self):
        result = evaluate({"sara", "elinalise", "swimsuit_sylphiette"})
        self.assertTrue(result.success)
        self.assertEqual(result.route, "sara")

    def test_mixed_incomplete_routes_do_not_pass(self):
        self.assertFalse(evaluate({"eris", "elinalise", "swimsuit_sylphiette"}).success)
        self.assertFalse(evaluate({"ghislaine", "rudeus", "swimsuit_sylphiette"}).success)


if __name__ == "__main__":
    unittest.main()
