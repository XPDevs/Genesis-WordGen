"""What Genesis says: communicative functions built from clause grammar.

There is no sentence bank in this project.  Each method below states *what* the
engine wants to communicate (a definition, an uncertainty, a follow-up about a
topic, a refusal to perform an action) and composes it from:

* clause specifications realised by :mod:`wordgen.speaker` (grammar: auxiliary
  order, negation, agreement, inversion, punctuation);
* content supplied by the symbolic layers (the user's own words, a retrieved
  definition, a remembered fact);
* lexical alternatives that the n-gram predictor scores token by token.

Alternative *wordings* are alternative grammatical structures, not stored
sentences.  The chosen structure and its score are recorded so the decision can
be inspected.
"""

from __future__ import annotations

from .speaker import ClauseSpec, Sentence, Speaker, lower_initial

ARTICLES = ("a", "an", "the")


class Wording:
    """Compose spoken replies for each communicative function."""

    def __init__(self, speaker: Speaker, knowledge=None) -> None:
        self.speaker = speaker
        self.knowledge = knowledge

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _clause(self, **fields) -> ClauseSpec:
        return ClauseSpec(**fields)

    def _question(self, **fields) -> ClauseSpec:
        return ClauseSpec(kind="wh" if fields.get("wh") else "yesno", **fields)

    def _sentence(self, spec: ClauseSpec) -> Sentence:
        return self.speaker.sentence(spec)

    def _say(self, *parts) -> str:
        return self.speaker.compose(*parts).text

    def _pick_sentence(self, specs, purpose: str) -> Sentence:
        return self.speaker.sentence(self.speaker.pick(list(specs), purpose))

    def _echo(self, text: str) -> Sentence:
        """Present grounded content (a value, a definition, a list entry)."""
        text = (text or "").strip()
        if text and text[-1] not in ".!?":
            text += "."
        return self.speaker.echo(text)

    # Definition patterns that name an abstract field rather than count
    # instance, so the subject takes no indefinite article.
    _ABSTRACT_HEADS = (
        "field", "area", "branch", "discipline", "study", "practice", "set",
        "collection", "body", "class", "category", "type", "kind", "process",
        "method", "technique", "system",
    )

    @classmethod
    def _article_for(cls, term: str) -> str:
        """Choose a or an from the first sound of the term."""
        first = term.strip().split()[0] if term.strip() else ""
        if not first:
            return "a"
        if first.isupper() and len(first) <= 5:
            return "an" if first[0] in "AEFHILMNORSX" else "a"
        word = first.casefold()
        if word.startswith(("uni", "use", "one", "eu")):
            return "a"
        return "an" if word[:1] in "aeiou" else "a"

    @classmethod
    def _is_abstract_head(cls, definition: str) -> bool:
        words = definition.split()
        head = words[1].casefold() if len(words) > 1 else ""
        return head in cls._ABSTRACT_HEADS

    @staticmethod
    def _lower_term(term: str) -> str:
        """Lower a common-noun term; keep acronyms and proper names intact."""
        if not term:
            return term
        if term.isupper() or (term[0].isupper() and not term[1:].islower()):
            return term
        return term[0].lower() + term[1:]

    @staticmethod
    def _split_article(definition: str) -> tuple[str, str]:
        """Separate a definition's leading article from its noun phrase."""
        words = definition.split()
        if len(words) > 1 and words[0].casefold() in ARTICLES:
            return words[0], " ".join(words[1:])
        return "", definition

    # ------------------------------------------------------------------
    # social openings and closings
    # ------------------------------------------------------------------

    def _greeting_question(self) -> Sentence:
        return self._pick_sentence([
            self._question(wh="what", modal="would", subject="you", verb="like", objects=("to talk about",)),
            self._question(wh="what", modal="can", subject="I", verb="help", objects=("you",), tail="with"),
            self._question(wh="what", modal="would", subject="you", verb="like", objects=("to discuss",)),
        ], "greeting")

    def greeting(self) -> str:
        return self._say(self.speaker.word("hello"), self._greeting_question())

    def greeting_for(self, part: str) -> str:
        return self._say(self.speaker.word(f"good {part}"), self._greeting_question())

    def farewell(self) -> str:
        return self._say(
            self.speaker.word("goodbye"),
            self._pick_sentence([
                self._clause(subject="I", verb="hope", complementiser="that",
                             embedded_text="the rest of your day goes well"),
                self._clause(subject="it", verb="be", tense="past", complement="good to talk to you"),
            ], "farewell"),
        )

    def small_talk(self) -> str:
        state = self._pick_sentence([
            self._clause(subject="I", verb="operate", progressive=True, adverbs="normally"),
            self._clause(subject="I", verb="work", progressive=True, tail="as expected"),
        ], "self_state")
        return self._say(state,
                         self._sentence(self._clause(subject="I", verb="appreciate", objects=("the question",))),
                         self._sentence(self._ask_spec("next")))

    def program_identity(self) -> str:
        return self._say(
            self._pick_sentence([
                self._clause(subject="I", verb="be", complement="a program rather than a person"),
                self._clause(subject="I", verb="be", complement="a rule-based program, not a living thing"),
            ], "program_identity"),
            self._sentence(self._clause(subject="I", modal="can", verb="discuss",
                                        objects=("what you would like to talk about",), adverbs="still")),
        )

    def origin(self) -> str:
        return self._say(
            self._sentence(self._clause(subject="I", verb="run", tail="locally as a Python program")),
            self._sentence(self._clause(subject="I", verb="have", negation=True, objects=("a home town",))),
        )

    def name_intro(self, name: str) -> str:
        return self._say(
            self.speaker.word("hello"),
            self._sentence(self._clause(subject="it", verb="be", complement="good to meet you", tail=f", {name}")),
            self._sentence(self._ask_spec("next")),
        )

    def name_known(self, name: str) -> str:
        return self._say(self._sentence(self._clause(
            subject="you", verb="tell", tense="past", objects=("me",),
            embedded_text=f"your name is {name}")))

    def name_unknown(self) -> str:
        return self._say(self._sentence(self._clause(
            subject="you", verb="tell", perfect=True, negation=True,
            objects=("me your name",), tail="yet")))

    def recap(self, topics: list[str]) -> str:
        return self._say(self._sentence(self._clause(
            subject="we", verb="talk", perfect=True, tail=f"about {self._join_list(topics)}",
            front="so far")))

    def no_topics(self) -> str:
        return self._say(
            self._sentence(self._clause(subject="we", verb="have", perfect=True, negation=True,
                                        objects=("a topic yet",))),
            self._sentence(self._ask_spec("next")),
        )

    def repeat(self, text: str) -> str:
        return self._say(self._echo(f"I said: {text}"))

    def backchannel(self) -> str:
        lead = self.speaker.pick([
            self._clause(word="right"),
            self._clause(word="understood"),
            self._clause(subject="I", verb="see"),
        ], "backchannel")
        return self._say(self._sentence(lead), self._sentence(self._ask_spec("next")))

    def help_offer(self) -> str:
        return self._say(
            self._sentence(self._clause(subject="I", modal="can", verb="help", objects=("with that",))),
            self._sentence(self._ask_spec("goal")),
        )

    def answer_pending(self, phrase: str, topic: str = "") -> str:
        acknowledgement = self._echo(f"I see: {phrase}.")
        if topic:
            return self._say(acknowledgement, self._sentence(self._ask_spec("interest", topic)))
        return self._say(acknowledgement, self._sentence(self._ask_spec("next")))

    def acknowledge_bare(self, word: str) -> str:
        return self._say(self.speaker.word(word), self._sentence(self._ask_spec("next")))

    def elaborate(self, term: str, definition: str, parent: str = "", details: str = "") -> str:
        return self.definition(term, definition, parent, details)

    def elaborate_unknown(self, topic: str) -> str:
        return self._say(
            self._sentence(self._clause(subject="I", verb="have", negation=True,
                                        objects=(f"more detail about {topic}",),
                                        tail="in my loaded knowledge")),
            self._sentence(self._ask_spec("wonder", topic)),
        )

    def more_general(self) -> str:
        return self._say(
            self._sentence(self._clause(subject="I", modal="can", verb="go", objects=("further",),
                                        tail="if you name the part you want")),
            self._sentence(self._ask_spec("next")),
        )

    @staticmethod
    def _join_list(items: list[str]) -> str:
        cleaned = [item for item in items if item]
        if not cleaned:
            return ""
        if len(cleaned) == 1:
            return cleaned[0]
        return ", ".join(cleaned[:-1]) + " and " + cleaned[-1]

    def thanks(self) -> str:
        welcome = self._sentence(self._clause(subject="you", verb="be", complement="welcome"))
        closing = self._pick_sentence([
            self._question(wh="what", modal="would", subject="you", verb="like", objects=("to do next",)),
            self._clause(kind="imperative", verb="let", objects=("me know what you need next",)),
        ], "closing")
        return self._say(welcome, closing)

    def apology_received(self) -> str:
        return self._say(
            self._sentence(self._clause(subject="that", verb="be", complement="all right")),
            self._sentence(self._question(wh="what", modal="would", subject="you", verb="like", objects=("help with",))),
        )

    def cannot_comply(self) -> str:
        first = self._clause(subject="I", verb="understand", objects=("the instruction",))
        second = self.speaker.pick([
            self._clause(subject="I", modal="can", negation=True, verb="carry", objects=("it",), particle="out",
                         tail="unless an appropriate action tool is available"),
            self._clause(subject="I", modal="can", negation=True, verb="perform", objects=("the instruction",),
                         tail="without a connected action tool"),
        ], "refusal")
        return self._say(self.speaker.coordinate(first, second))

    def request_clarification(self) -> str:
        return self._say(
            self._sentence(self._clause(subject="I", modal="can", verb="try", objects=("to help",))),
            self._sentence(self.speaker.pick([
                self._question(wh="what outcome", subject="you", verb="look", progressive=True, tail="for"),
                self._question(wh="what result", subject="you", verb="want"),
            ], "clarification")),
        )

    def disclaim_preference(self) -> str:
        return self._say(self.speaker.choose([
            [
                self._sentence(self._clause(subject="I", verb="have", negation=True,
                                            objects=("personal feelings or preferences",))),
                self._sentence(self._clause(subject="I", modal="can", verb="discuss", objects=("the subject",),
                                            adverbs="still")),
            ],
            [
                self._sentence(self._clause(subject="I", verb="have", negation=True,
                                            objects=("personal experiences or preferences",))),
                self._sentence(self._clause(subject="I", modal="can", verb="compare", objects=("the relevant information",))),
            ],
        ], "personal_limits"))

    def self_description(self) -> str:
        return self._say(self.speaker.choose([
            [
                self._sentence(self._clause(subject="I", verb="be", complement="a rule-based language engine")),
                self._sentence(self._clause(subject="I", verb="have", negation=True,
                                            objects=("feelings or personal experiences",))),
                self._sentence(self._clause(subject="I", modal="can", verb="discuss", objects=("what you are feeling",))),
            ],
            [
                self._sentence(self._clause(subject="I", verb="have", negation=True,
                                            objects=("a personal emotional state",))),
                self._sentence(self._clause(subject="I", verb="be", complement="a rule-based engine rather than a person")),
                self._sentence(self._clause(subject="I", modal="can", verb="discuss", objects=("what you are feeling",))),
            ],
        ], "self_description"))

    # ------------------------------------------------------------------
    # uncertainty and acknowledgement
    # ------------------------------------------------------------------

    def uncertainty(self, *, topic: str = "", context: str = "this conversation") -> str:
        options = []
        if topic:
            options.append(self._clause(subject="I", verb="have", negation=True,
                                        objects=(f"enough information about {topic}",), tail="to answer that reliably"))
        else:
            options.append(self._clause(subject="I", verb="have", negation=True,
                                        objects=(f"enough information in {context}",), tail="to answer that"))
            options.append(self._clause(subject="I", modal="can", negation=True, verb="establish",
                                        objects=("the answer",), tail="from the information currently available"))
        question = self._pick_sentence(options, "uncertainty")
        follow_up = self._pick_sentence([
            self._question(subject="you", modal="can", verb="give", objects=("me some context",)),
            self._question(wh="what details", modal="can", subject="you", verb="provide"),
        ], "uncertainty_followup")
        return self._say(question, follow_up)

    def uncertainty_yes_no(self) -> str:
        return self._say(self._pick_sentence([
            self._clause(subject="I", modal="can", negation=True, verb="determine", objects=("that",),
                         tail="from the information available in this conversation"),
            self._clause(subject="I", verb="have", negation=True,
                         objects=("enough evidence in the current context",), tail="to confirm or deny that"),
        ], "yes_no_uncertainty"))

    def nearest_concept(self, phrase: str, anchor: str, definition: str) -> str:
        """Answer by generalising from the closest loaded concept.

        This deliberately avoids a dead-end refusal: it offers the nearest
        grounded concept instead, without pretending the unknown term itself is
        described by that definition.
        """
        definition = definition.strip().rstrip(".")
        return self._say(self._echo(f"Nearest concept: {anchor}. {definition}."))

    def form_inference(self, phrase: str, category: str, note: str) -> str:
        """Generalise from the word's morphology when nothing is close enough."""
        note = note.strip().rstrip(".")
        note = note[:1].upper() + note[1:] if note else note
        return self._say(self._echo(f"By its form, {phrase} looks like {category}. {note}."))

    def uncertainty_definition(self, phrase: str) -> str:
        return self._say(self._pick_sentence([
            self._clause(subject="I", verb="have", negation=True,
                         objects=(f"a definition for {phrase} in my loaded knowledge file",), tail="yet"),
            self._clause(subject="the current knowledge files", verb="contain", negation=True,
                         objects=(f"a reliable definition for {phrase}",)),
        ], "unknown_definition"))

    def unknown_message(self) -> str:
        return self._say(self.speaker.choose([
            [
                self._sentence(self._clause(subject="I", verb="be", negation=True, complement="sure",
                                            embedded=ClauseSpec(subject="I", verb="understand", perfect=True,
                                                                objects=("that",)))),
                self._sentence(self._question(subject="you", modal="can", verb="rephrase", objects=("it",),
                                              tail="or add a little context")),
            ],
            [
                self._sentence(self._clause(subject="I", modal="could", negation=True, verb="build",
                                            objects=("a reliable interpretation",), tail="from that message")),
                self._sentence(self._question(subject="you", modal="can", verb="explain", objects=("what you mean",))),
            ],
        ], "unknown_message"))

    def unknown_query(self) -> str:
        return self._say(self._pick_sentence([
            self._clause(subject="I", verb="find", perfect=True, negation=True,
                         objects=("enough supported information",), tail="to answer that yet"),
            self._clause(subject="I", modal="can", negation=True, verb="answer", objects=("that",),
                         tail="reliably from the current knowledge and conversation"),
        ], "unknown_query"))

    def acknowledge_statement(self) -> str:
        return self._say(
            self.speaker.word("understood"),
            self._pick_sentence([
                self._question(wh="what part", modal="would", subject="you", verb="like", objects=("to explore further",)),
                self._question(wh="what", modal="would", subject="you", verb="like",
                               objects=("to know or discuss about that",)),
            ], "statement_followup"),
        )

    def acknowledge_opinion(self) -> str:
        return self._say(
            self._pick_sentence([
                self._clause(subject="I", verb="understand", objects=("your view",)),
                self._clause(subject="that", verb="be", complement="your perspective"),
            ], "opinion_acknowledgement"),
            self._sentence(self._ask_spec("reason")),
        )

    def acknowledge_topic(self, topic: str) -> str:
        return self._say(self._sentence(
            self._clause(subject="you", verb="mention", tense="past", objects=(topic,))))

    def acknowledge_event(self, clause_text: str) -> str:
        return self._say(self._pick_sentence([
            self._clause(subject="you", verb="mention", tense="past", complementiser="that",
                         embedded_text=clause_text),
            self._clause(word=f"so {clause_text}"),
        ], "event_acknowledgement"))

    def reflect_event(self, event_text: str) -> str:
        return self._say(self._pick_sentence([
            self._clause(subject="it", verb="sound", complementiser="as though", embedded_text=event_text),
            self._clause(subject="it", verb="sound", complementiser="like", embedded_text=event_text),
        ], "event_reflection"))

    def reflect_opinion(self, proposition: str) -> str:
        return self._say(self._pick_sentence([
            self._clause(subject="I", verb="understand", complementiser="that",
                         embedded_text=f"you think {proposition}"),
            self._clause(subject="your view", verb="be", complementiser="that", embedded_text=proposition, front="so"),
        ], "opinion_reflection"))

    def acknowledge_goal(self) -> str:
        return self._say(
            self._sentence(self._clause(subject="I", modal="can", verb="help", objects=("you think that through",))),
            self._sentence(self._ask_spec("goal")),
        )

    def emotion(self, emotion: str, polarity: int, *, detailed: bool = True) -> str:
        target = emotion if detailed else "that way"
        if polarity > 0 and not detailed:
            return self._say(self._sentence(self._clause(subject="I", verb="be", complement="glad", tail="to hear that")))
        if polarity < 0:
            spec = self._clause(subject="I", verb="be", complement="sorry",
                                embedded=ClauseSpec(subject="you", verb="feel", progressive=True, complement=target))
        elif polarity > 0:
            spec = self._clause(subject="I", verb="be", complement="glad",
                                embedded=ClauseSpec(subject="you", verb="feel", progressive=True, complement=target))
        else:
            spec = self._clause(subject="I", verb="hear", perfect=True, complementiser="that",
                                embedded=ClauseSpec(subject="you", verb="feel", complement=target))
        return self._say(self._sentence(spec))

    # ------------------------------------------------------------------
    # follow-up questions
    # ------------------------------------------------------------------

    def _ask_spec(self, focus: str, topic: str = "") -> ClauseSpec:
        subject_topic = topic or "it"
        catalogue = {
            "experience": [
                self._question(wh="what", subject="that", verb="be", tense="past", complement="like", tail="for you"),
                self._question(wh="how", subject="that", verb="feel", tense="past", tail="at the time"),
            ],
            "feeling": [
                self._question(wh="how", subject="you", verb="feel", progressive=True, tail="about it now"),
                self._question(wh="how", subject="you", verb="feel", tail="about that"),
            ],
            "detail": [
                self._question(wh="what", verb="stand", tense="past", tail=f"out to you about {subject_topic}"),
                self._question(wh="what", modal="would", subject="you", verb="like", objects=(f"to say about {subject_topic}",)),
            ],
            "explore": [
                self._question(wh="what", modal="would", subject="you", verb="like", objects=(f"to explore about {subject_topic}",)),
                self._question(wh="what", verb="matter", objects=(f"most to you about {subject_topic}",)),
            ],
            "reason": [
                self._question(wh="what", verb="lead", tense="past", objects=("you to that view",)),
                self._question(wh="what", verb="matter", objects=("most to you here",)),
            ],
            "goal": [
                self._question(wh="what", modal="would", verb="be", complement="most useful to start with"),
                self._question(wh="what", verb="be", complement="the main thing you want to achieve"),
            ],
            "enjoy": [
                self._question(wh="what", subject="you", verb="enjoy", objects=(f"most about {subject_topic}",)),
                self._question(wh="what", verb="interest", objects=(f"you most about {subject_topic}",)),
            ],
            "bother": [
                self._question(wh="what", verb="bother", objects=(f"you most about {subject_topic}",)),
            ],
            "finding": [
                self._question(wh="how", subject="you", verb="find", progressive=True, objects=(subject_topic,)),
            ],
            "study": [
                self._question(wh="what", subject="you", verb="study", progressive=True, tail="at the moment"),
            ],
            "knowledge": [
                self._question(wh="what", subject="you", verb="know", objects=(f"about {subject_topic}",), adverbs="already"),
                self._question(wh="what details", modal="can", subject="you", verb="share", objects=(f"about {subject_topic}",)),
            ],
            "interest": [
                self._question(wh="what", verb="interest", objects=(f"you about {subject_topic}",)),
                self._question(wh="what", subject="you", verb="find", tail=f"most interesting about {subject_topic}"),
            ],
            "wonder": [
                self._question(wh="what", modal="would", subject="you", verb="like",
                               objects=(f"to know about {subject_topic}",)),
            ],
            "concern": [
                self._question(wh="what part of it", verb="be", complement="on your mind", tail="most"),
                self._question(wh="what", modal="would", subject="you", verb="like", objects=("to work out about it",)),
            ],
            "next": [
                self._question(wh="what", modal="would", subject="you", verb="like", objects=("to do next",)),
            ],
            "work_out": [
                self._question(wh="what", modal="would", subject="you", verb="like", objects=("to work out about it",)),
            ],
            "happened": [
                self._question(subject="you", verb="want", objects=("to talk about it",)),
                self._question(subject="you", modal="would", verb="like",
                               objects=(f"to talk about what happened with {subject_topic}",)),
            ],
        }
        options = catalogue.get(focus) or catalogue["explore"]
        return self.speaker.pick(options, f"ask_{focus}")

    def ask(self, focus: str, topic: str = "") -> str:
        return self._say(self._sentence(self._ask_spec(focus, topic)))

    # ------------------------------------------------------------------
    # remembered facts and grounded answers
    # ------------------------------------------------------------------

    def no_user_facts(self) -> str:
        return self._say(self._pick_sentence([
            self._clause(subject="you", verb="tell", perfect=True, negation=True, objects=("me anything",), tail="yet"),
            self._clause(subject="I", verb="have", negation=True, objects=("any recorded facts about you",), tail="yet"),
        ], "no_user_facts"))

    def facts(self, items: list[str]) -> str:
        return self._say(self._echo(f"From what you have told me in this session, I have these details: {'; '.join(items)}"))

    def recall_relation(self, statement: str, value: str) -> str:
        return self._say(self.speaker.choose([
            [self._sentence(self._clause(subject="you", verb="tell", tense="past", objects=("me",),
                                        embedded_text=f"{statement} {value}"))],
            [self._sentence(self._clause(predicate=f"{statement} {value}", front="from what you told me earlier"))],
        ], "relation_recall"))

    def noted_relation(self, statement: str, value: str) -> str:
        return self._say(self._pick_sentence([
            self._clause(subject="I", verb="note", perfect=True, complementiser="that", embedded_text=f"{statement} {value}"),
            self._clause(subject="you", verb="tell", tense="past", objects=("me",), complementiser="that",
                         embedded_text=f"{statement} {value}"),
        ], "relation_intro"))

    def recall_measurement(self, subject: str, value: str, property_name: str) -> str:
        return self._say(self.speaker.choose([
            [self._sentence(self._clause(subject=f"your {subject}", verb="have",
                                         objects=(f"{value} of {property_name}",)))],
            [self._sentence(self._clause(subject=f"the {subject}", verb="have", tense="past",
                                         objects=(f"{value} of {property_name}",), front="earlier"))],
        ], "measurement_recall"))

    def noted_measurement(self, subject: str, value: str, property_name: str) -> str:
        embedded = ClauseSpec(subject=f"your {subject}", verb="have", objects=(f"{value} of {property_name}",))
        return self._say(
            self._pick_sentence([
                self._clause(subject="I", verb="note", perfect=True, complementiser="that", embedded=embedded),
                self._clause(subject="you", verb="mention", tense="past", complementiser="that", embedded=embedded),
            ], "measurement_intro"),
            self._sentence(self._ask_spec("work_out")),
        )

    def recall_property(self, subject: str, value: str) -> str:
        return self._say(self.speaker.choose([
            [self._sentence(self._clause(subject=f"your {subject}", verb="be", complement=value))],
            [self._sentence(self._clause(subject="you", verb="describe", tense="past", objects=(f"your {subject}",),
                                         tail=f"as {value}", front="earlier"))],
        ], "property_recall"))

    def answer_yes_no(self, answer: bool, *, evidence: bool = False) -> str:
        sentences = [self.speaker.word("yes" if answer else "no")]
        if evidence:
            sentences.append(self._sentence(self._clause(
                subject="that", verb="match", objects=("what you told me earlier",))))
        return self._say(*sentences)

    def answer_bare(self, value: str) -> str:
        return self._say(self._echo(value))

    def relation_property(self, term: str, property_name: str, value: str) -> str:
        return self._say(self._echo(f"{term} — {property_name}: {value}"))

    def search_results(self, text: str) -> str:
        return self._say(self._echo(f"The closest entries in my loaded knowledge are: {text}"))

    # ------------------------------------------------------------------
    # knowledge answers
    # ------------------------------------------------------------------

    def identity(self, name: str, creator: str, approach: str) -> str:
        first = self._sentence(self._clause(subject="I", verb="be", complement=name, tail=f", developed by {creator}"))
        second = self._sentence(self._clause(subject="I", verb="be", complement=lower_initial(approach.strip())))
        return self._say(first, second)

    def creator(self, name: str, creator: str) -> str:
        return self._say(self._sentence(self._clause(subject=name, verb="be", tense="past", tail=f"developed by {creator}")))

    def capabilities(self, name: str, creator: str, descriptions: list[str]) -> str:
        parts = [self._sentence(self._clause(subject="I", verb="be", complement=name, tail=f", developed by {creator}"))]
        for index, description in enumerate(descriptions):
            description = description.strip().rstrip(".")
            if not description:
                continue
            parts.append(self._sentence(self._clause(
                subject="I", modal="can", predicate=description, adverbs="also" if index else "")))
        return self._say(*parts)

    _PROPER_DEFINITION_STARTS = {
        "British", "English", "European", "American", "African", "Asian",
        "Earth", "Sun", "Moon", "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday", "January", "February", "March",
        "April", "May", "June", "July", "August", "September", "October",
        "November", "December", "Genesis-SPT-7.0",
    }

    def _starts_proper(self, text: str) -> bool:
        first = text.split(maxsplit=1)[0].strip(",.;:") if text else ""
        if not first or not first[:1].isupper():
            return False
        if first.isupper() and len(first) > 1:
            return True
        return first in self._PROPER_DEFINITION_STARTS

    def definition(self, term: str, definition: str, parent: str = "", details: str = "") -> str:
        text = definition.strip().rstrip(".")
        article, rest = self._split_article(text)
        acronym = term.isupper() and len(term) > 1
        if acronym:
            # "DNA is a molecule", not "A DNA is a molecule".
            subject = term
            complement = text if self._starts_proper(text) else text[:1].lower() + text[1:]
        elif article.casefold() in {"a", "an"}:
            lower_term = self._lower_term(term)
            if self._is_abstract_head(text):
                subject = lower_term
            else:
                subject = f"{self._article_for(lower_term)} {lower_term}"
            complement = lower_initial(text)
        else:
            subject = term
            # Definitions are stored as sentences, so they begin with a capital.
            # After "X is" they read as a complement and take lower case, unless
            # they genuinely start with a proper noun or an acronym.
            complement = text if self._starts_proper(text) else text[:1].lower() + text[1:]
        parts = [self._sentence(self._clause(subject=subject, verb="be", complement=complement))]
        if parent:
            parts.append(self._sentence(self._clause(subject="it", verb="be",
                                                     objects=(f"a kind of {parent} in this knowledge base",))))
        if details:
            parts.append(self._echo(f"Recorded details: {details}"))
        return self._say(*parts)

    def compare(self, left: str, left_definition: str, right: str, right_definition: str) -> str:
        return self._say(self._echo(f"{left}: {left_definition} {right}: {right_definition}"))

    def taxonomy(self, *, child: str = "", parent: str = "", supported: bool = True) -> str:
        if supported:
            return self._say(
                self.speaker.word("yes"),
                self._sentence(self._clause(subject=f"a {child}", verb="be", objects=(f"a type of {parent}",),
                                            front="according to my loaded knowledge")),
            )
        return self._say(self.speaker.choose([
            [
                self._sentence(self._clause(subject="my loaded classification", verb="place", negation=True,
                                            objects=(child,), tail=f"under {parent}")),
                self._sentence(self._clause(subject="that", modal="may", negation=True, verb="establish",
                                            objects=("that the claim is false",), adverbs="alone")),
            ],
            [
                self._sentence(self._clause(subject="the current knowledge base", verb="provide", negation=True,
                                            objects=("enough relationship data to confirm that classification",))),
            ],
        ], "taxonomy_uncertain"))

    def classification_unknown(self) -> str:
        return self._say(self._pick_sentence([
            self._clause(subject="I", modal="can", negation=True, verb="establish", objects=("that classification",),
                         tail="from the concepts and relationships currently loaded"),
            self._clause(subject="my loaded knowledge", verb="contain", negation=True,
                         objects=("the relationships needed for that classification",)),
        ], "classification_unknown"))

    def arithmetic(self, result: str) -> str:
        return self._say(self._echo(result))

    def division_by_zero(self) -> str:
        first = self._clause(subject="division by zero", verb="be", complement="undefined")
        second = self._clause(subject="I", modal="can", negation=True, verb="provide", objects=("a finite result",))
        return self._say(self.speaker.coordinate(first, second, connector="so"))

    def impossible(self, reason: str) -> str:
        return self._say(self._sentence(self._clause(subject="that", verb="be", negation=True,
                                                    complement="possible", tail=f"because {reason}")))
