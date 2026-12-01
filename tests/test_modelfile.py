"""Tests for the portable single-file model bundles."""

from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

from wordgen.knowledge import DEFAULT_DIALOGUE_LEXICON, DEFAULT_KNOWLEDGE
from wordgen.lexicon import DEFAULT_WORDS
from wordgen.modelfile import FORMAT, load_engine, read_manifest, write_model
from wordgen.predictor import TokenPredictor


class ModelFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.predictor = TokenPredictor()
        self.predictor.train([
            "The cat sat on the mat.",
            "A compiler translates source code.",
            "The dog chased the cat.",
        ])

    def _write(self) -> Path:
        path = Path(self.temporary.name) / "test-model.gwm"
        write_model(
            path,
            predictor=self.predictor,
            words_path=DEFAULT_WORDS,
            knowledge_path=DEFAULT_KNOWLEDGE,
            dialogue_path=DEFAULT_DIALOGUE_LEXICON,
        )
        return path

    def test_payload_roundtrip_preserves_counts(self) -> None:
        payload = self.predictor.to_payload()
        restored = TokenPredictor()
        self.assertTrue(restored.load_payload(payload))
        self.assertEqual(restored.capacity()["learned_units"],
                         self.predictor.capacity()["learned_units"])
        self.assertEqual(restored.stats()["tokens"], self.predictor.stats()["tokens"])

    def test_bundle_carries_counts_and_data_not_sentences(self) -> None:
        path = self._write()
        manifest = read_manifest(path)
        self.assertEqual(manifest["format"], FORMAT)
        self.assertEqual(manifest["cells"], self.predictor.capacity()["learned_units"])
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
        for required in ("counts/keys.bin", "data/words.txt", "data/knowledge.jsonl",
                         "data/dialogue.jsonl", "manifest.json", "tokens.json"):
            self.assertIn(required, names)
        self.assertFalse(any("sentence" in name for name in names))

    def test_loaded_engine_reads_knowledge_from_the_bundle(self) -> None:
        path = self._write()
        engine, manifest, holder = load_engine(path)
        try:
            self.assertEqual(manifest["cells"], self.predictor.capacity()["learned_units"])
            self.assertEqual(engine.knowledge_base.path.parent, Path(holder.name))
            self.assertGreater(engine.knowledge_base.stats()["concepts"], 700)
            response = engine.process("What is a compiler?").response
            self.assertIn("translates source code", response)
            self.assertGreater(engine.predictor.capacity()["learned_units"], 0)
        finally:
            holder.cleanup()


if __name__ == "__main__":
    unittest.main()
