import io
import unittest
from contextlib import redirect_stdout

from wordgen.cli import main as cli_main
from wordgen.engine import Engine
from wordgen.predictor import (
    TokenPredictor,
    corpus_from_knowledge,
    detokenise,
    tokenise_for_prediction,
)


class PredictorTests(unittest.TestCase):
    def setUp(self):
        self.model = TokenPredictor()
        self.model.train([
            "The quick brown fox jumps over the lazy dog.",
            "The dog barks at the postman every morning.",
            "A quick brown fox runs through the field.",
        ])

    def test_counts_build_a_ranked_distribution(self):
        predictions = self.model.distribution("The quick brown")
        self.assertTrue(predictions)
        self.assertEqual(predictions[0].token, "fox")
        probabilities = [item.probability for item in predictions]
        self.assertEqual(probabilities, sorted(probabilities, reverse=True))
        self.assertTrue(all(0 < probability <= 1 for probability in probabilities))

    def test_unseen_context_backs_off_to_shorter_evidence(self):
        predictions = self.model.distribution("zargleflorp wumpet")
        self.assertTrue(predictions)
        self.assertTrue(all(item.order <= 1 for item in predictions))

    def test_fluent_sentence_scores_higher_than_scrambled(self):
        fluent = self.model.sequence_logprob("The dog barks at the postman.")
        scrambled = self.model.sequence_logprob("Postman the at barks dog the.")
        self.assertGreater(fluent, scrambled)

    def test_observation_adapts_the_counts(self):
        self.model.observe("The zargleflorp dances nightly in the garden.")
        predictions = self.model.distribution("The zargleflorp")
        self.assertEqual(predictions[0].token, "dances")

    def test_generation_stops_and_respects_the_allowed_vocabulary(self):
        allowed = {
            "the", "fox", "dog", "brown", "quick", "jumps", "over", "lazy",
            "barks", "at", "postman", "runs", "through", "field",
        }
        generation = self.model.generate("The quick", max_tokens=10, allowed=allowed.__contains__)
        self.assertTrue(generation.text.startswith("The quick"))
        self.assertTrue(generation.steps)
        self.assertTrue(set(generation.tokens) <= allowed | {".", ",", "!", "?", ";", ":"})

    def test_generation_is_deterministic_without_sampling(self):
        first = self.model.generate("The dog", max_tokens=8)
        second = self.model.generate("The dog", max_tokens=8)
        self.assertEqual(first.text, second.text)

    def test_tokenisation_and_detokenisation_round_trip_punctuation(self):
        tokens = tokenise_for_prediction("The dog barks, then sleeps.")
        self.assertEqual(detokenise(tokens), "the dog barks, then sleeps.")


class EnginePredictionTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()

    def test_engine_counts_a_model_from_project_data(self):
        stats = self.engine.predictor.stats()
        self.assertEqual(stats["order"], 5)
        self.assertGreater(stats["tokens"], 500_000)
        self.assertGreater(stats["sentences"], 50_000)
        # The counted table is in the millions of learned units, which is what
        # the capacity report calls parameter equivalents.
        self.assertGreater(stats["counted_continuations"], 1_000_000)

    def test_corpus_includes_knowledge_and_grammar_prose(self):
        documents = corpus_from_knowledge(self.engine.knowledge_base)
        self.assertTrue(any("sentence" in document.lower() for document in documents))
        self.assertTrue(any("clause" in document.lower() for document in documents))
        self.assertGreater(len(documents), 700)

    def test_every_turn_reports_next_token_predictions_and_traces_them(self):
        result = self.engine.process("What is a knowledge graph?")
        self.assertTrue(result.prediction.candidates)
        self.assertGreater(result.prediction.response_score, -20)
        stages = [step.stage for step in result.reasoning_trace]
        self.assertIn("token prediction", stages)

    def test_counts_are_cached_and_reloaded(self):
        second = Engine()
        self.assertTrue(second.predictor.stats()["cache_hit"])
        self.assertGreater(second.predictor.stats()["counted_continuations"], 1_000_000)

    def test_session_learning_adds_counted_tokens(self):
        before = self.engine.predictor.stats()["tokens"]
        self.engine.process("The heron waited beside the weir.")
        self.assertGreater(self.engine.predictor.stats()["tokens"], before)

    def test_cli_predict_shows_ranked_tokens(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = cli_main(["--predict", "What is a knowledge"])
        rendered = output.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("Next-token prediction", rendered)
        self.assertIn("p=", rendered)
        self.assertIn("no neural network", rendered.lower())

    def test_cli_continue_generates_and_reports_each_step(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = cli_main(["--continue", "The knowledge graph", "--tokens", "8"])
        rendered = output.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("Token-by-token continuation", rendered)
        self.assertIn("Stopped after", rendered)


if __name__ == "__main__":
    unittest.main()
