import json
from pathlib import Path
import unittest

from response_parser import parse


class ResponseParserTests(unittest.TestCase):
    def test_incomplete_generation_is_not_a_success(self):
        path = Path(__file__).parent / "results/retries/97701/original_response.jsonl"
        row = json.loads(path.read_text())
        with self.assertRaises(ValueError):
            parse(row["raw"])

    def test_complete_saved_responses_keep_their_coordinates(self):
        root = Path(__file__).parent / "results"
        for filename in ("predictions.jsonl", "exam_raw.jsonl"):
            for line in (root / filename).read_text().splitlines():
                row = json.loads(line)
                if str(row["photo_id"]) == "97701":
                    continue
                raw_boxes = parse(row["raw"])
                normalized = []
                for x1, y1, x2, y2 in raw_boxes:
                    x1, x2 = sorted((x1, x2)); y1, y2 = sorted((y1, y2))
                    x1, y1 = max(0., x1 / 1000), max(0., y1 / 1000)
                    x2, y2 = min(1., x2 / 1000), min(1., y2 / 1000)
                    if x2 - x1 > .002 and y2 - y1 > .002:
                        normalized.append(dict(left=round(x1, 4), top=round(y1, 4),
                                               width=round(x2 - x1, 4), height=round(y2 - y1, 4)))
                self.assertEqual(normalized, row["boxes"], row["photo_id"])

    def test_empty_response_requires_explicit_empty_list(self):
        self.assertEqual(parse("[]"), [])
        for value in ("", "no butterflies", "```json\n[]", "{}", '[{"bbox_2d": [0, 1, 2]}]'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse(value)


if __name__ == "__main__":
    unittest.main()
