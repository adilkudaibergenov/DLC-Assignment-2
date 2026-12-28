"""Local handover checks. Run from the folder containing predict.py and models/."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

from predict import score_csv

MODELS = Path(__file__).resolve().parent / "models"


class HandoverTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "sample.csv"
        self.dest = Path(temp.name) / "predicted.csv"

    def scored(self, header, rows):
        with self.source.open("w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows([header, *rows])
        score_csv(self.source, self.dest, MODELS)
        with self.dest.open(encoding="utf-8", newline="") as f:
            actual_header, *data = list(csv.reader(f))
        self.assertEqual(actual_header, header + ["score", "alert"])
        self.assertEqual([r[:-2] for r in data], rows)
        self.assertTrue(all(0 <= float(r[-2]) <= 1 and r[-1] in {"0", "1"} for r in data))
        return [float(r[-2]) for r in data]

    def test_events(self):
        rows = [["007", "E5 E22 E5 E7"], ["008", "[E5,E22,E5,E7]"],
                ["009", "E9999"], ["010", "E5 " * 310]]
        scores = self.scored(["id", "events"], rows)
        self.assertAlmostEqual(scores[0], scores[1], places=6)
        self.assertGreater(scores[0], 0.9)

    def test_urls_and_batch_boundary(self):
        rows = [[f"{i:04d}", "https://fixture.invalid/", "NA,\ncheck"] for i in range(257)]
        self.scored(["id", "url", "note"], rows)

    def test_header_only(self):
        self.assertEqual(self.scored(["events"], []), [])

    def test_bad_input_does_not_destroy_previous_output(self):
        self.dest.write_text("original", encoding="utf-8")
        for data in ("url,events\n", "url,score\n", "id\n", "events\nE5\nbad\n",
                     "events\n\n", "events\nE5,E7\n", "url,url\n", "events\n" + "E5\n" * 256 + "bad\n"):
            self.source.write_text(data, encoding="utf-8")
            with self.assertRaises(ValueError):
                score_csv(self.source, self.dest, MODELS)
            self.assertEqual(self.dest.read_text(encoding="utf-8"), "original")
        with self.assertRaises(ValueError):
            score_csv(self.source, self.source, MODELS)


if __name__ == "__main__":
    main()
