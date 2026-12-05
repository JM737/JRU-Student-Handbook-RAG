import unittest
from pathlib import Path
from types import SimpleNamespace

from pypdf import PdfReader

from handbook_lookup import answer_university_president


class PresidentLookupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        docs_dir = Path(__file__).resolve().parents[1] / "documents"
        cls.pages = [
            SimpleNamespace(
                page_content=page.extract_text(),
                metadata={"source": path.name, "page": page_number},
            )
            for path in sorted(docs_dir.glob("*.pdf"))
            for page_number, page in enumerate(PdfReader(path).pages)
        ]

    def test_all_handbooks_answer_with_officer_list_citations(self):
        for question in (
            "Who is the current president of Jose Rizal University",
            "Who's the president of JRU?",
        ):
            with self.subTest(question=question):
                answer = answer_university_president(question, self.pages)
                self.assertIn("Vicente K. Fabella", answer or "")
                expected_sources = {
                    "2024-2025-COL-Student-Handbook.pdf · page 7",
                    "ESD-GI-2026-2027.pdf · page 4",
                    "JHS-GI-2026-2027.pdf · page 4",
                    "SHS-GI-2026-2027.pdf · page 5",
                }
                sources = {line[2:] for line in answer.splitlines() if line.startswith("- ")}
                self.assertEqual(sources, expected_sources)

    def test_other_questions_use_normal_retrieval(self):
        for question in (
            "Who is the vice president of JRU?",
            "Who is the current president of the Philippines?",
            "Who was the first president of JRU?",
            "What are the enrollment requirements?",
        ):
            with self.subTest(question=question):
                self.assertIsNone(answer_university_president(question, self.pages))

    def test_conflicting_officer_lists_do_not_claim_a_current_president(self):
        question = "Who is the current president of JRU?"
        updated_page = SimpleNamespace(
            page_content="OFFICERS OF THE ADMINISTRATION\n\nMARIA A. SANTOS\nPresident\n",
            metadata={"source": "updated-guide.pdf", "page": 1},
        )

        answer = answer_university_president(question, [*self.pages, updated_page])

        self.assertIn("different names for university president", answer or "")
        self.assertIn("updated-guide.pdf · page 2", answer or "")
