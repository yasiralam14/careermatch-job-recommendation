from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from careermatch.text import infer_seniority, split_skills, tokenize


class TextTests(unittest.TestCase):
    def test_split_skills_deduplicates_and_cleans(self) -> None:
        skills = split_skills("Python, SQL, python, Machine Learning; NLP")
        self.assertEqual(skills, ["Python", "SQL", "Machine Learning", "NLP"])

    def test_infer_seniority(self) -> None:
        self.assertEqual(infer_seniority("Machine Learning Intern"), "intern")
        self.assertEqual(infer_seniority("Senior Data Engineer"), "senior")
        self.assertEqual(infer_seniority("Operations Manager"), "manager")

    def test_tokenize_removes_stopwords(self) -> None:
        self.assertEqual(tokenize("Data Analyst at the Company"), ["data", "analyst", "company"])


if __name__ == "__main__":
    unittest.main()

