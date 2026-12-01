"""Tests for answering unknown terms by generalisation rather than refusal."""

from __future__ import annotations

import unittest

from wordgen.engine import Engine


class GeneralisationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = Engine()

    def test_unknown_term_is_anchored_to_a_known_concept(self) -> None:
        response = self.engine.process("What is a quantum computer?").response
        self.assertIn("computer", response.casefold())
        self.assertNotIn("do not have a definition", response.casefold())

    def test_unknown_word_generalises_from_its_suffix(self) -> None:
        response = self.engine.process("What is florpology?").response
        self.assertIn("field of study", response)
        self.assertNotIn("do not have a definition", response.casefold())

    def test_known_concepts_still_get_their_real_definition(self) -> None:
        response = self.engine.process("What is a compiler?").response
        self.assertIn("translates source code", response)

    def test_generalisation_is_traced_as_inference(self) -> None:
        result = self.engine.process("What is florpology?")
        self.assertTrue(any("generalisation" in str(step.to_dict()).casefold() for step in result.reasoning_trace))


if __name__ == "__main__":
    unittest.main()
