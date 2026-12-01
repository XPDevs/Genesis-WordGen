import unittest

from wordgen.engine import Engine


class ConversationFlowTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()

    def say(self, text):
        return self.engine.process(text).response

    # -- rituals -------------------------------------------------------

    def test_backchannel_keeps_the_floor_open(self):
        self.assertIn("Hello", self.say("Hello"))
        reply = self.say("ok")
        self.assertIn(reply[-1], "?!.")
        self.assertIn("?", reply)

    def test_small_talk_does_not_claim_feelings(self):
        reply = self.say("How are you?")
        self.assertTrue(any(word in reply.lower() for word in ("working", "operating", "running")))
        self.assertNotIn("i feel happy", reply.lower())
        self.assertTrue(reply.endswith("?"))

    def test_time_of_day_greeting(self):
        self.assertTrue(self.say("Good morning.").startswith("Good morning."))

    def test_farewell(self):
        reply = self.say("Goodbye.")
        self.assertTrue(reply.startswith("Goodbye."))
        self.assertIn(reply[-1], ".!")

    def test_program_identity_question(self):
        reply = self.say("Are you a robot?")
        self.assertIn("program", reply.lower())
        self.assertNotIn("i am human", reply.lower())

    def test_origin_question(self):
        reply = self.say("Where are you from?")
        self.assertIn("home town", reply.lower())

    def test_name_is_remembered(self):
        self.say("My name is Sam.")
        reply = self.say("What is my name?")
        self.assertIn("Sam", reply)

    def test_unknown_name_is_not_invented(self):
        reply = self.say("What is my name?")
        self.assertIn("have not told me", reply.lower())

    def test_recap_lists_earlier_topics(self):
        self.say("I like tea.")
        reply = self.say("What were we talking about?")
        self.assertIn("tea", reply.lower())
        self.assertIn("talked", reply.lower())

    def test_repeat_reports_the_last_answer(self):
        first = self.say("What is a compiler?")
        reply = self.say("Say that again.")
        self.assertIn("I said", reply)
        self.assertIn("translates source code", reply)

    def test_tell_me_more_elaborates_on_the_concept(self):
        self.say("What is a compiler?")
        reply = self.say("Tell me more about compilers.")
        self.assertIn("translates source code", reply)

    def test_tell_me_more_is_honest_when_nothing_is_loaded(self):
        reply = self.say("Tell me more about zargleflorp.")
        self.assertIn("do not have more detail", reply.lower())

    # -- answering the assistant's own question ------------------------

    def test_short_reply_is_read_as_an_answer(self):
        question = self.say("I like tea.")
        self.assertIn("?", question)
        reply = self.say("The taste.")
        self.assertIn("I see", reply)
        self.assertIn("taste", reply.lower())
        self.assertIn("tea", reply.lower())

    def test_bare_yes_is_accepted_as_an_answer(self):
        self.say("I like tea.")
        reply = self.say("No.")
        self.assertTrue(reply.startswith("No."))

    # -- variety -------------------------------------------------------

    def test_repeated_moves_do_not_repeat_identical_sentences(self):
        first = self.say("Hello")
        second = self.say("Hi")
        self.assertNotEqual(first, second)

    # -- capacity ------------------------------------------------------

    def test_capacity_maps_counts_to_parameter_equivalents(self):
        capacity = self.engine.predictor.capacity()
        stats = self.engine.predictor.stats()
        self.assertEqual(capacity["learned_units"], stats["counted_continuations"])
        self.assertGreater(capacity["learned_units"], 1_000_000)
        self.assertGreater(capacity["reference_per_learned_unit"], 10)
        self.assertLess(capacity["fraction_of_reference"], 0.05)


if __name__ == "__main__":
    unittest.main()
