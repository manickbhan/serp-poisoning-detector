"""Tests for the released detector. Run: python -m unittest discover tests

Each test names the intent it guards. Expected scores come from the production scorer's own pinned
values for these two pages (``expected_scores.json``), not from this package.
"""

import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import serp_poison  # noqa: E402
from serp_poison import __main__ as cli  # noqa: E402
from serp_poison import formats, model  # noqa: E402

EXAMPLES = os.path.join(ROOT, "examples")
PROVIDERS = os.path.join(EXAMPLES, "providers")


def load(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as fh:
        return json.load(fh)


EXPECTED = load(os.path.dirname(os.path.abspath(__file__)), "expected_scores.json")


class SameModelAsProduction(unittest.TestCase):
    """Intent: the release is the v2 model as deployed, not a lookalike (same scores to 1e-12)."""

    def test_example_pages_score_as_the_production_scorer_pinned(self):
        for case in EXPECTED:
            with self.subTest(case["example"]):
                verdict = serp_poison.check(load(EXAMPLES, case["example"]))
                self.assertAlmostEqual(verdict["score"], case["score"], places=12)
                self.assertEqual(verdict["poisoned"], case["poisoned"])

    def test_weights_hold_the_46_inputs_and_the_published_thresholds(self):
        m = model.load()
        self.assertEqual(list(m["features"]), list(model.FEATURE_NAMES))
        self.assertEqual(len(m["trees"]), 400)
        self.assertEqual(round(model.threshold("desktop"), 2), 0.42)
        self.assertEqual(round(model.threshold("mobile"), 2), 0.60)


class EveryProviderFormat(unittest.TestCase):
    """Intent: readers can check SERPs from the providers the paper compares; one page, one score."""

    def test_the_same_page_scores_the_same_in_every_provider_shape(self):
        plain = serp_poison.check(load(EXAMPLES, "poisoned-plumber-near-me-austin.json"))
        for name in ("valueserp", "serpapi", "dataforseo", "brightdata"):
            with self.subTest(name):
                data = load(PROVIDERS, f"plumber-near-me-austin.{name}.json")
                self.assertEqual(formats.detect(data), name)
                got = serp_poison.check(data)
                self.assertEqual(got["organic_results"], 10)
                self.assertEqual(got["location"], "Austin,Texas,United States")
                self.assertEqual(got["device"], "mobile")
                self.assertEqual(got["score"], plain["score"])


    def test_location_option_stands_in_for_a_numeric_location_code(self):
        data = load(PROVIDERS, "plumber-near-me-austin.dataforseo.json")
        del data["tasks"][0]["data"]["location_name"]
        data["tasks"][0]["data"]["location_code"] = 1026201
        self.assertFalse(serp_poison.check(data)["applies"])
        got = serp_poison.check(data, location="Austin,Texas,United States")
        self.assertTrue(got["poisoned"])


class OnlyCitySearches(unittest.TestCase):
    """Intent: v2 judges only page 1-2 searches targeted at a city or region (model card limits)."""

    def test_a_country_level_search_is_not_judged(self):
        data = load(EXAMPLES, "poisoned-plumber-near-me-austin.json")
        data["location"] = "United States"
        verdict = serp_poison.check(data)
        self.assertFalse(verdict["applies"])
        self.assertIsNone(verdict["score"])

    def test_a_valueserp_page_three_is_not_judged(self):
        data = load(PROVIDERS, "plumber-near-me-austin.valueserp.json")
        data["search_parameters"]["page"] = 3
        self.assertFalse(serp_poison.check(data)["applies"])

    def test_page_three_is_not_judged(self):
        data = load(EXAMPLES, "poisoned-plumber-near-me-austin.json")
        data["page"] = 3
        self.assertFalse(serp_poison.check(data)["applies"])


class CheckScript(unittest.TestCase):
    """Intent: the check-your-SERP script prints a verdict and its exit status says poisoned or clean."""

    def run_cli(self, *args):
        out = io.StringIO()
        with redirect_stdout(out):
            code = cli.main(list(args))
        return code, out.getvalue()

    def test_poisoned_page_exits_1_and_says_poisoned(self):
        code, out = self.run_cli(os.path.join(EXAMPLES, "poisoned-plumber-near-me-austin.json"))
        self.assertEqual(code, 1)
        self.assertIn("POISONED", out)

    def test_clean_page_exits_0(self):
        code, out = self.run_cli(os.path.join(EXAMPLES, "clean-centralia-plumber.json"))
        self.assertEqual(code, 0)
        self.assertIn("clean", out)

    def test_runs_as_a_module_with_no_packages(self):
        proc = subprocess.run(
            [sys.executable, "-s", "-E", "-m", "serp_poison", "--json",
             os.path.join(EXAMPLES, "clean-centralia-plumber.json")],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(json.loads(proc.stdout)["poisoned"])


if __name__ == "__main__":
    unittest.main()
