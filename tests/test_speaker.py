import unittest
from pathlib import Path

from wordgen.engine import Engine
from wordgen.knowledge import KnowledgeBase
from wordgen.lexicon import Lexicon
from wordgen.predictor import TokenPredictor, corpus_from_knowledge
from wordgen.speaker import ClauseSpec, Speaker
from wordgen.wording import Wording


class SpeakerGrammarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.knowledge = KnowledgeBase()
        cls.predictor = TokenPredictor().train(corpus_from_knowledge(cls.knowledge))
        cls.lexicon = Lexicon()
        cls.speaker = Speaker(cls.predictor, cls.lexicon)

    def say(self, spec):
        return self.speaker.compose(self.speaker.sentence(spec)).text

    def test_subject_verb_agreement(self):
        self.assertEqual(self.say(ClauseSpec(subject="she", verb="study")), "She studies.")
        self.assertEqual(self.say(ClauseSpec(subject="they", verb="study")), "They study.")
        self.assertEqual(self.say(ClauseSpec(subject="I", verb="be", complement="ready")), "I am ready.")
        self.assertEqual(self.say(ClauseSpec(subject="the dogs", verb="bark")), "The dogs bark.")

    def test_negation_uses_do_support_and_the_copula(self):
        self.assertEqual(
            self.say(ClauseSpec(subject="I", verb="have", negation=True, objects=("enough information",))),
            "I do not have enough information.",
        )
        self.assertEqual(
            self.say(ClauseSpec(subject="it", verb="be", negation=True, complement="possible")),
            "It is not possible.",
        )
        self.assertEqual(
            self.say(ClauseSpec(subject="I", modal="can", negation=True, verb="help")),
            "I cannot help.",
        )

    def test_perfect_and_progressive_aspect(self):
        self.assertEqual(
            self.say(ClauseSpec(subject="I", verb="note", perfect=True, objects=("that",))),
            "I have noted that.",
        )
        self.assertEqual(
            self.say(ClauseSpec(subject="you", verb="feel", progressive=True, complement="tired")),
            "You are feeling tired.",
        )
        self.assertEqual(
            self.say(ClauseSpec(subject="he", verb="go", tense="past")),
            "He went.",
        )

    def test_question_inversion(self):
        self.assertEqual(
            self.say(ClauseSpec(kind="wh", wh="what", modal="would", subject="you", verb="like",
                                objects=("to talk about",))),
            "What would you like to talk about?",
        )
        self.assertEqual(
            self.say(ClauseSpec(kind="yesno", subject="you", verb="like", objects=("tea",))),
            "Do you like tea?",
        )
        self.assertEqual(
            self.say(ClauseSpec(kind="yesno", subject="you", verb="be", complement="ready")),
            "Are you ready?",
        )

    def test_subject_question_keeps_finite_verb(self):
        self.assertEqual(
            self.say(ClauseSpec(kind="wh", wh="what", verb="bother", objects=("you most",))),
            "What bothers you most?",
        )

    def test_pronoun_object_precedes_a_particle(self):
        self.assertEqual(
            self.say(ClauseSpec(subject="I", modal="can", verb="carry", objects=("it",), particle="out")),
            "I can carry it out.",
        )
        self.assertEqual(
            self.say(ClauseSpec(subject="I", modal="can", verb="carry", objects=("the box",), particle="out")),
            "I can carry out the box.",
        )

    def test_imperative_uses_the_base_form(self):
        self.assertEqual(
            self.say(ClauseSpec(kind="imperative", verb="close", objects=("the door",))),
            "Close the door.",
        )

    def test_embedded_clause_and_complementiser(self):
        embedded = ClauseSpec(subject="your pc", verb="have", objects=("8 GB of RAM",))
        self.assertEqual(
            self.say(ClauseSpec(subject="I", verb="note", perfect=True, complementiser="that", embedded=embedded)),
            "I have noted that your pc has 8 GB of RAM.",
        )

    def test_every_token_carries_a_probability(self):
        spoken = self.speaker.compose(self.speaker.sentence(
            ClauseSpec(subject="I", verb="understand", objects=("the instruction",))))
        self.assertEqual(len(spoken.steps), len(spoken.tokens))
        self.assertTrue(all(0 < probability <= 1 for _, probability in spoken.steps))
        self.assertLess(spoken.mean_logprob, 0)

    def test_wording_choice_is_deterministic(self):
        specs = [
            ClauseSpec(kind="wh", wh="what", modal="would", subject="you", verb="like", objects=("to talk about",)),
            ClauseSpec(kind="wh", wh="what", modal="would", subject="you", verb="like", objects=("to discuss",)),
        ]
        first = self.speaker.pick(list(specs), "greeting")
        second = self.speaker.pick(list(specs), "greeting")
        self.assertEqual(first, second)
        self.assertTrue(self.speaker.last_choices)


class WordingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.knowledge = KnowledgeBase()
        cls.predictor = TokenPredictor().train(corpus_from_knowledge(cls.knowledge))
        cls.wording = Wording(Speaker(cls.predictor, Lexicon()), cls.knowledge)

    def test_definition_is_composed_with_its_article(self):
        text = self.wording.definition(
            "knowledge graph",
            "A graph-structured representation of entities and the relationships between them.",
            "knowledge representation",
        )
        self.assertTrue(text.startswith("A knowledge graph is a graph-structured representation"))
        self.assertIn("a kind of knowledge representation", text)

    def test_indefinite_article_agrees_with_the_term(self):
        self.assertTrue(self.wording.definition("computer", "An electronic or mechanical system.").startswith("A computer"))
        self.assertTrue(self.wording.definition("apple", "A round fruit.").startswith("An apple"))
        self.assertTrue(self.wording.definition("artificial intelligence", "A field of study.").startswith("Artificial intelligence"))

    def test_uncertainty_names_the_topic(self):
        text = self.wording.uncertainty(topic="the cinema")
        self.assertIn("the cinema", text)
        self.assertIn("not have enough information", text)

    def test_follow_up_questions_end_with_a_question_mark(self):
        for focus in ("experience", "feeling", "detail", "explore", "reason", "goal", "enjoy", "bother", "finding", "study"):
            text = self.wording.ask(focus, "tea")
            self.assertTrue(text.endswith("?"), f"{focus}: {text}")

    def test_identity_sentence_names_project_and_creator(self):
        text = self.wording.identity(
            "Genesis-SPT-7.0",
            "XPDevs",
            "A rule-based Python language engine that uses lexical data and explicit grammar.",
        )
        self.assertIn("Genesis-SPT-7.0", text)
        self.assertIn("XPDevs", text)
        self.assertNotIn(" .", text)

    def test_no_sentence_bank_remains(self):
        self.assertFalse(Path("genesis-dialogue.jsonl").exists())
        self.assertFalse(hasattr(self.knowledge, "responses"))
        source = Path("wordgen/conversation.py").read_text(encoding="utf-8")
        self.assertNotIn("format_map", source)
        self.assertNotIn("response_policy", source)


class EngineCompositionTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()

    def test_reply_is_generated_token_by_token(self):
        result = self.engine.process("Hello")
        self.assertTrue(result.response)
        generation = result.prediction.generation
        self.assertGreater(generation["tokens"], 0)
        self.assertTrue(generation["words"])
        self.assertTrue(all(0 < word["probability"] <= 1 for word in generation["words"]))

    def test_trace_reports_word_by_word_generation(self):
        result = self.engine.process("What is a compiler?")
        stages = [step.stage for step in result.reasoning_trace]
        self.assertIn("token prediction", stages)
        evidence = " ".join(step.evidence for step in result.reasoning_trace)
        self.assertIn("generated word by word", evidence)

    def test_same_prompt_and_state_give_the_same_wording(self):
        # Determinism is a property of the model, not of the number of turns:
        # two fresh sessions with the same first prompt compose the same reply.
        first = Engine().process("I like tea.")
        second = Engine().process("I like tea.")
        self.assertEqual(first.response, second.response)
        # Within one session the same move avoids repeating itself verbatim.
        varied = self.engine.process("I like tea.")
        again = self.engine.process("I like tea.")
        self.assertNotEqual(varied.response, again.response)

    def test_new_content_yields_a_new_sentence(self):
        first = self.engine.process("The dog chased the cat.")
        second = self.engine.process("The heron waited beside the weir.")
        self.assertIn("dog", first.response)
        self.assertIn("heron", second.response)
        self.assertNotEqual(first.response, second.response)


if __name__ == "__main__":
    unittest.main()
