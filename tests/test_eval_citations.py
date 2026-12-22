import unittest

from paperqa.eval import EvalRunner


class CitationExtractionTests(unittest.TestCase):
    def setUp(self):
        self.runner = EvalRunner.__new__(EvalRunner)

    def test_multiple_page_chunk_pairs_are_checked_pairwise(self):
        hits = [
            {"id": 0, "page": 1, "text": "page one"},
            {"id": 1, "page": 2, "text": "page two"},
        ]

        checks = self.runner._extract_citations(
            "Answer [来源: 第1页 / 片段0；第2页 / 片段1]", hits
        )

        self.assertEqual([(item.page, item.chunk_id, item.valid) for item in checks], [
            (1, 0, True),
            (2, 1, True),
        ])

    def test_single_page_can_cover_multiple_chunk_markers(self):
        hits = [
            {"id": 0, "page": 1, "text": "first"},
            {"id": 1, "page": 1, "text": "second"},
        ]

        checks = self.runner._extract_citations(
            "Answer [来源: 第1页 / 片段0、片段1]", hits
        )

        self.assertTrue(all(item.valid for item in checks))

    def test_multi_page_with_one_chunk_uses_retrieved_chunk_page(self):
        hits = [{"id": 1, "page": 2, "text": "page two"}]

        checks = self.runner._extract_citations(
            "Answer [来源: 第1页 / 第2页 / 片段1]", hits
        )

        self.assertEqual([(item.page, item.chunk_id, item.valid) for item in checks], [
            (2, 1, True),
        ])

    def test_missing_chunk_page_pair_is_still_invalid(self):
        hits = [{"id": 0, "page": 1, "text": "first"}]

        checks = self.runner._extract_citations(
            "Answer [来源: 第1页 / 片段0；第2页 / 片段1]", hits
        )

        self.assertEqual([(item.page, item.chunk_id, item.valid) for item in checks], [
            (1, 0, True),
            (2, 1, False),
        ])


if __name__ == "__main__":
    unittest.main()
