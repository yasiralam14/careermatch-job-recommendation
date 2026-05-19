from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from careermatch.features import FEATURE_NAMES, feature_vector


class FeatureTests(unittest.TestCase):
    def test_feature_vector_shape_and_matches(self) -> None:
        student = {
            "skills": ["Python", "SQL"],
            "target_titles": ["Data Analyst"],
            "preferred_locations": ["New York, NY"],
            "education_level": "bachelors",
        }
        job = {
            "skills": ["Python", "Tableau"],
            "title": "Data Analyst",
            "location": "New York, NY",
            "seniority": "mid",
            "required_education": "bachelors",
        }
        row = feature_vector(student, job, {"python"}, retrieval_score=0.7)
        self.assertEqual(len(row), len(FEATURE_NAMES))
        self.assertEqual(row[0], 1.0)
        self.assertEqual(row[3], 1.0)
        self.assertEqual(row[-1], 0.7)


if __name__ == "__main__":
    unittest.main()

