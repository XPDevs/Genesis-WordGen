"""Compositional conversation analysis and response generation.

The symbolic engine already knows how to answer *knowledge* questions from
``genesis-knowledge.jsonl`` and how to recall explicit facts from
``genesis-dialogue-lexicon.jsonl``.  This module adds the missing conversational
layer: it identifies what the user actually talked about (an event, an emotion,
a preference, an opinion or a follow-up question) and builds a reply from
reusable discourse moves using those extracted pieces.

It is deliberately not a prompt-to-response table.  The same procedures apply
to unseen sentences, and every reply is assembled from:

* a conversational move selected from the meaning (react, reflect, ask);
* a phrase copied/transformed from the user's own utterance; and
* wording supplied by the editable dialogue data files.

No language model, external API or neural component is involved.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from .knowledge import normalise


# General English function words. These describe grammar, not responses.
_STOP_WORDS = {
    "a", "an", "the", "and", "but", "or", "if", "then", "so", "because",
    "as", "at", "by", "for", "from", "in", "into", "of", "on", "onto",
    "to", "with", "without", "about", "over", "under", "between", "through",
    "i", "me", "my", "mine", "we", "us", "our", "ours", "you", "your",
    "yours", "he", "him", "his", "she", "her", "hers", "they", "them",
    "their", "theirs", "it", "its", "this", "that", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "can", "could", "may", "might", "must", "not", "no",
    "very", "really", "quite", "rather", "just", "too", "also", "still",
    "again", "already", "ever", "never", "always", "sometimes", "often",
    "today", "tonight", "yesterday", "tomorrow", "now", "then", "later",
    "morning", "afternoon", "evening", "night", "week", "weekend", "weekends",
    "month", "year", "time", "day", "days", "lot", "bit", "little",
}

# Time expressions are trimmed from the end of a reflected clause so that the
# reply talks about the event rather than repeating "today" mechanically.
_TIME_TAIL = re.compile(
    r"\s+(?:today|tonight|yesterday|tomorrow|this morning|this afternoon|"
    r"this evening|last night|last week|last weekend|last month|last year|"
    r"at the moment|right now)\s*$",
    re.I,
)

_PREPOSITION_PHRASE = re.compile(
    r"\b(?:about|with|at|in|on|from|for|to)\s+([^,.!?;]+)",
    re.I,
)

_EMOTION_CUE = re.compile(
    r"\b(?:i am|i'm|i feel|i felt|i was|i've been|i have been)\s+"
    r"(?:(?:so|really|very|quite|rather|pretty|a bit|a little|extremely)\s+)*"
    r"([a-z][a-z' -]{1,40}?)(?=[.!?,;]|\s+(?:and|but|because|when|while)\b|$)",
    re.I,
)

_QUESTION_WORDS = {"what", "who", "which", "whose", "where", "when", "why", "how"}


@dataclass
class ConversationFrame:
    """The conversational meaning of a user turn."""

    text: str
    kind: str = "statement"          # emotion | event | preference | opinion | question | statement
    topic: str = ""
    event: str = ""
    subject: str = ""
    predicate: str = ""
    object: str = ""
    emotion: str = ""
    emotion_polarity: int = 0        # +1 positive, -1 negative, 0 unknown
    relation: str = ""
    relation_value: str = ""
    question_word: str = ""
    features: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "topic": self.topic,
            "event": self.event,
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "emotion": self.emotion,
            "emotion_polarity": self.emotion_polarity,
            "relation": self.relation,
            "relation_value": self.relation_value,
            "question_word": self.question_word,
            "features": dict(self.features),
        }


@dataclass
class ConversationReply:
    text: str
    confidence: float = 0.7
    features: dict[str, Any] = field(default_factory=dict)


class ConversationEngine:
    """Analyse dialogue turns and compose grounded conversational replies."""

    def __init__(self, lexicon=None, knowledge=None, wording=None):
        self.lexicon = lexicon
        self.knowledge = knowledge
        self.wording = wording

    # ------------------------------------------------------------------
    # analysis
    # ------------------------------------------------------------------

    def analyse(self, text: str, meaning=None, intent=None, context=None) -> ConversationFrame:
        raw = (text or "").strip()
        lower = raw.lower().rstrip("?.! ")
        frame = ConversationFrame(text=raw)
        tokens = re.findall(r"[a-z0-9']+", lower)
        frame.features["tokens"] = tokens

        props = list(getattr(meaning, "propositions", []) or [])
        prop = self._salient_property(props)
        if prop is not None:
            frame.subject = str(prop.arguments.get("agent", "") or "")
            frame.predicate = str(prop.predicate or "")
            frame.object = str(
                prop.arguments.get("patient")
                or prop.arguments.get("location")
                or prop.arguments.get("attribute")
                or ""
            )
            # Copular and feeling predicates describe a state or identity, not
            # an event the user did.
            if re.sub(r"[^a-z]", "", frame.predicate.lower()) in {
                "am", "is", "are", "was", "were", "be", "been", "being",
                "feel", "feels", "felt", "seem", "seems", "become", "becomes",
            }:
                frame.features["state"] = True
        elif re.match(
            r"^(?:i|we)\s+(?:am|is|are|was|were|feel|felt|seem|seems|become|became)\b",
            lower,
        ):
            # Shallow parses may not produce a proposition for a state/identity
            # sentence, but the surface pattern is still recognisable.
            frame.features["state"] = True

        # Whether the user is talking about their own experience or about a
        # third party. Follow-up questions differ: "what was that like for
        # you?" only makes sense in the first case.
        frame.features["user_centred"] = bool(
            re.search(r"\b(?:i|i'm|i've|i'll|i'd|we|we're|we've|my|our|me|us)\b", lower)
        )

        # 1. Explicit user-centred relations are already extracted by
        # DialogueKnowledge before the realiser runs.
        facts = list(getattr(getattr(context, "knowledge", None), "facts", []) or [])
        current_facts = [f for f in facts if getattr(f, "source_text", "") == raw]
        if current_facts:
            fact = current_facts[-1]
            frame.relation = fact.relation
            frame.relation_value = fact.value
            frame.features["relation_fact"] = fact.to_dict()

        # 2. Emotion disclosure.  Cue words are loaded from the dialogue data
        # file; the fallback regex covers adjectives not yet in that vocabulary.
        frame.emotion, frame.emotion_polarity = self._find_emotion(lower)

        # 3. The event/experience clause, reflected into second person.
        frame.event = self._find_event(raw, lower, frame.emotion)

        # 4. A concrete topic the user introduced.
        frame.topic = self._find_topic(raw, lower, frame, prop)

        # 5. Question information.
        if intent is not None and getattr(intent, "name", "") in {"wh_question", "yes_no_question"}:
            frame.kind = "question"
            slots = getattr(intent, "slots", {}) or {}
            frame.question_word = str(slots.get("wh_word", "") or "")
        if not frame.question_word:
            frame.question_word = next((w for w in tokens if w in _QUESTION_WORDS), "")
        if raw.rstrip().endswith("?"):
            frame.kind = "question"

        # 6. A short reply to the question the assistant just asked is an
        # answer, not a new topic.  It is handled only when the grounded
        # knowledge and fact paths have declined the turn, so it cannot
        # override a real information request.
        if frame.kind != "question" and context is not None and getattr(context, "pending_question", ""):
            if self._can_be_an_answer(raw, lower, meaning, intent):
                phrase = self._answer_phrase(raw)
                if phrase:
                    frame.kind = "answer"
                    frame.features["answer_phrase"] = phrase

        # 7. Remaining conversational classification.
        if frame.kind != "question" and frame.kind != "answer":
            if frame.emotion:
                frame.kind = "emotion"
            elif frame.relation in {"likes", "dislikes", "wants", "bought", "owns", "uses", "studies"}:
                frame.kind = "preference"
            elif intent is not None and getattr(intent, "name", "") == "assertion_opinion":
                frame.kind = "opinion"
            elif frame.event and not frame.features.get("state"):
                frame.kind = "event"
            else:
                frame.kind = "statement"
        return frame

    # ------------------------------------------------------------------
    # reply composition
    # ------------------------------------------------------------------

    def respond(
        self,
        frame: ConversationFrame,
        *,
        meaning=None,
        intent=None,
        context=None,
    ) -> ConversationReply | None:
        """Build a conversational reply, or return ``None`` if this turn is not
        better served by an existing knowledge/fact/action path."""
        if frame is None:
            return None
        if frame.kind == "emotion":
            return self._reply_emotion(frame)
        if frame.kind == "event":
            return self._reply_event(frame)
        if frame.kind == "preference":
            return self._reply_preference(frame)
        if frame.kind == "opinion":
            return self._reply_opinion(frame, meaning)
        if frame.kind == "question":
            return self._reply_question(frame, context)
        if frame.kind == "answer":
            return self._reply_answer(frame, context)
        if frame.kind == "statement" and (frame.event or frame.topic):
            return self._reply_statement(frame)
        return None

    def follow_up(self, frame: ConversationFrame) -> str:
        """Return a topic-aware follow-up for an existing acknowledgement."""
        if frame.relation in {"likes", "enjoys"}:
            return self._reply("preference_followup_likes", topic=frame.topic or "it")
        if frame.relation == "dislikes":
            return self._reply("preference_followup_dislikes", topic=frame.topic or "it")
        if frame.relation == "wants":
            return self._reply("preference_followup_wants", topic=frame.topic or "that")
        if frame.relation == "bought":
            return self._reply("preference_followup_bought", topic=frame.topic or "it")
        if frame.relation == "studies":
            return self._reply("preference_followup_studies", topic=frame.topic or "it")
        if frame.topic:
            return self._reply("topic_followup", topic=frame.topic)
        return ""

    # -- individual moves -------------------------------------------------

    def _reply_emotion(self, frame: ConversationFrame) -> ConversationReply:
        emotion = self._display(frame.emotion)
        if frame.emotion_polarity < 0:
            first = self._reply("emotion_negative", emotion=emotion)
        elif frame.emotion_polarity > 0:
            first = self._reply("emotion_positive", emotion=emotion)
        else:
            first = self._reply("emotion_neutral", emotion=emotion)

        parts = [first]
        if frame.event and normalise(frame.event) not in normalise(emotion):
            parts.append(self._reply("event_reflect", event=frame.event))
        if frame.topic:
            parts.append(self._reply("emotion_followup_topic", topic=frame.topic))
        else:
            parts.append(self._reply("emotion_followup"))
        return self._compose(parts, frame, confidence=0.85, move="emotion_reflection")

    def _reply_event(self, frame: ConversationFrame) -> ConversationReply:
        event = self._clause_display(frame.event)
        parts = [self._reply("event_reflect", event=event)]
        if not frame.features.get("user_centred"):
            parts.append(self._reply("event_general_followup"))
        elif frame.emotion:
            parts.append(self._reply("event_emotion_followup", emotion=self._display(frame.emotion)))
        elif frame.topic:
            parts.append(self._reply("event_topic_followup", topic=frame.topic))
        else:
            parts.append(self._reply("event_followup"))
        return self._compose(parts, frame, confidence=0.78, move="event_reflection")

    def _reply_preference(self, frame: ConversationFrame) -> ConversationReply:
        # The relation acknowledgement itself is produced by the existing
        # relation path; this method adds a genuine follow-up about the object.
        follow = self.follow_up(frame)
        if not follow:
            return None
        return self._compose([follow], frame, confidence=0.75, move="preference_followup")

    def _reply_opinion(self, frame: ConversationFrame, meaning) -> ConversationReply:
        proposition = self._opinion_text(frame, meaning)
        if proposition:
            first = self._reply("opinion_reflect", proposition=proposition)
        else:
            first = self._reply("opinion_acknowledgement")
        follow = self._reply("opinion_followup")
        return self._compose([first, follow], frame, confidence=0.75, move="opinion_reflection")

    def _reply_question(self, frame: ConversationFrame, context) -> ConversationReply | None:
        lower = frame.text.lower().rstrip("?.! ")

        # Questions about the assistant itself must not fabricate feelings or
        # experiences, but they can still receive a direct conversational reply.
        if re.search(r"\b(?:how are you|how do you feel|are you (?:okay|all right|happy|sad)|"
                     r"what do you think|do you (?:like|love|hate|feel|remember))\b", lower):
            if re.search(r"\b(?:how are you|how do you feel|are you (?:okay|all right))\b", lower):
                return self._compose([self._reply("self_state")], frame, 0.9, "self_state")
            # Personal preference/opinion questions are handled by the
            # existing non-fabrication policy in the realiser.

        # A short follow-up such as "why?" or "what about it?" refers to the
        # previous turn.  Only use that memory when the question contains no
        # new topic of its own.
        if context is not None and self._is_short_followup(frame):
            previous = getattr(context, "last_frame", None)
            if previous is not None and getattr(previous, "topic", ""):
                return self._compose(
                    [self._reply("followup_recall", topic=previous.topic),
                     self._reply("followup_why")],
                    frame, 0.72, "contextual_followup",
                )

        if frame.topic:
            return self._compose(
                [self._reply("question_topic_unknown", topic=frame.topic),
                 self._reply("question_topic_next", topic=frame.topic)],
                frame, 0.62, "question_clarification",
            )

        # The existing uncertainty policy is more appropriate for generic
        # unanswerable questions, so let the realiser select it.
        return None

    def _reply_answer(self, frame: ConversationFrame, context) -> ConversationReply:
        """Acknowledge the user's answer to the assistant's own question."""
        phrase = str(frame.features.get("answer_phrase", "")).strip()
        topic = getattr(context, "pending_topic", "") or frame.topic
        if not topic and 1 <= len(phrase.split()) <= 4:
            topic = phrase
        if phrase.casefold().strip(".!") in {"yes", "yeah", "yep", "no", "nope", "not really", "maybe"}:
            return self._compose([self._reply("answer_bare", word=phrase)], frame, 0.7,
                                 "answer_acknowledgement")
        return self._compose([self._reply("answer_pending", phrase=phrase, topic=topic)],
                             frame, 0.72, "answer_acknowledgement")

    def _can_be_an_answer(self, raw: str, lower: str, meaning, intent) -> bool:
        """Decide whether a turn answers the assistant's question.

        Only fragments and genuine replies qualify.  A new command ("Close the
        door."), a statement about someone else ("She is happy.") or an
        emotional disclosure ("I am tired.") is new material, not an answer,
        even when a question is still open.
        """
        words = re.findall(r"[a-z']+", lower)
        if not words:
            return False
        if words[0] in _QUESTION_WORDS:
            return False
        # A new imperative is a new instruction.
        if getattr(intent, "name", "") == "command":
            first = words[0]
            if self.lexicon is not None and any(
                match.pos in {"verb", "auxiliary", "modal"}
                for match in self.lexicon.matches(first)
            ):
                return False
        props = list(getattr(meaning, "propositions", []) or [])
        for prop in props:
            agent = str(getattr(prop, "arguments", {}).get("agent", "") or "").casefold()
            if agent and agent not in {"i", "we", "you"}:
                return False
            if agent in {"i", "we"} and not lower.startswith("because"):
                return False
        # Feelings are handled by the emotion path, not as answers.
        if self._find_emotion(lower)[0]:
            return False
        return True

    def _answer_phrase(self, raw: str) -> str:
        """Reduce a short reply to the part that answers the question."""
        text = (raw or "").strip().rstrip(".! ")
        if not text or text.endswith("?"):
            return ""
        text = re.sub(r"^(?:well|so|oh|ah|um|er|hmm)\b[, ]*", "", text, flags=re.I)
        text = re.sub(r"^(?:because|since)\s+", "", text, flags=re.I)
        text = re.sub(r"^(?:i think|i'd say|i would say|probably|maybe)\s+", "", text, flags=re.I)
        text = text.strip(" ,;:")
        if not text or len(text.split()) > 12:
            return ""
        words = text.split()
        # Lower a capitalised common word, but keep "I" and proper nouns.
        if words and words[0][:1].isupper() and words[0][1:].islower() and words[0].casefold() != "i":
            words[0] = words[0].lower()
            text = " ".join(words)
        return text

    def _reply_statement(self, frame: ConversationFrame) -> ConversationReply:
        if frame.event:
            parts = [self._reply("statement_reflect", clause=self._clause_display(frame.event))]
            if frame.features.get("state"):
                parts.append(self._reply("statement_followup"))
            elif frame.topic:
                parts.append(self._reply("topic_followup", topic=frame.topic))
            else:
                parts.append(self._reply("statement_followup"))
            return self._compose(parts, frame, 0.7, "statement_reflection")
        return self._compose(
            [self._reply("topic_acknowledgement", topic=frame.topic)],
            frame, 0.62, "topic_acknowledgement",
        )

    # ------------------------------------------------------------------
    # extraction helpers
    # ------------------------------------------------------------------

    def _salient_property(self, props: list[Any]) -> Any | None:
        if not props:
            return None
        # Prefer an event-bearing proposition over a later copular/feeling
        # clause ("My boss shouted at me and I feel awful").
        for prop in reversed(props):
            arguments = getattr(prop, "arguments", {}) or {}
            predicate = str(getattr(prop, "predicate", "") or "")
            if arguments and predicate not in {"be", "feel", "seem", "become"}:
                return prop
        for prop in reversed(props):
            if getattr(prop, "arguments", None):
                return prop
        return props[-1]

    def _find_emotion(self, lower: str) -> tuple[str, int]:
        positive = list(self._cues("positive_emotion"))
        difficult = list(self._cues("difficult_emotion"))
        emotion_context = re.search(
            r"\b(?:i am|i'm|i feel|i felt|i was|i've been|i have been)\b", lower
        )
        if not emotion_context:
            return "", 0
        for cue in sorted(positive, key=len, reverse=True):
            if re.search(r"\b" + re.escape(cue) + r"\b", lower[emotion_context.start():]):
                return cue, 1
        for cue in sorted(difficult, key=len, reverse=True):
            if re.search(r"\b" + re.escape(cue) + r"\b", lower[emotion_context.start():]):
                return cue, -1
        match = _EMOTION_CUE.search(lower)
        if match:
            phrase = self._clean_phrase(match.group(1))
            # Keep an adjective or adjective phrase, not a whole event clause
            # or a noun phrase such as "a teacher".
            phrase = re.split(r"\b(?:about|with|at|in|on|from|for|to)\b", phrase, maxsplit=1)[0].strip()
            if re.match(r"^(?:a|an|the|some|any|my|your|his|her|our|their)\b", phrase, re.I):
                return "", 0
            if phrase:
                return phrase, self._polarity_from_words(phrase)
        return "", 0

    def _polarity_from_words(self, phrase: str) -> int:
        negative = {
            "awful", "bad", "terrible", "horrible", "dreadful", "rough", "rubbish",
            "exhausted", "drained", "stressed", "overwhelmed", "lonely", "anxious",
            "nervous", "hurt", "disappointed", "frustrated", "annoyed", "miserable",
            "unhappy", "sad", "upset", "worried", "angry", "tired", "ill", "sick",
        }
        positive = {
            "good", "great", "wonderful", "lovely", "amazing", "happy", "glad",
            "pleased", "excited", "proud", "relieved", "calm", "content", "fine",
            "brilliant", "fantastic", "excellent", "cheerful", "hopeful",
        }
        words = set(re.findall(r"[a-z']+", phrase))
        if words & negative:
            return -1
        if words & positive:
            return 1
        return 0

    def _find_event(self, raw: str, lower: str, emotion: str) -> str:
        if not raw or raw.rstrip().endswith("?"):
            return ""
        clauses = self._split_clauses(raw)
        emotion_clause = ""
        if emotion:
            emotion_clause = re.search(
                r"\b(?:i am|i'm|i feel|i felt|i was|i've been|i have been)\b.*$", lower
            )
        for clause in clauses:
            cleaned = clause.strip(" ,;:")
            if not cleaned:
                continue
            candidate_lower = cleaned.lower()
            # Skip a pure feeling clause; the emotion is already represented.
            if emotion_clause and normalise(cleaned) == normalise(emotion_clause.group(0)):
                continue
            if re.fullmatch(r"(?:i am|i'm|i feel|i felt|i was|i've been|i have been)\s+\w+", candidate_lower):
                continue
            if not self._looks_like_event(cleaned):
                continue
            reflected = self._to_second_person(cleaned)
            reflected = reflected.strip(" ,;:.")
            reflected = _TIME_TAIL.sub("", reflected).strip(" ,;:.")
            if reflected and emotion and self._content_words(reflected) <= self._content_words(emotion):
                # A pure feeling clause ("you are really tired") adds nothing
                # beyond the emotion already acknowledged.
                continue
            if reflected:
                return reflected
        return ""

    def _find_topic(self, raw: str, lower: str, frame: ConversationFrame, prop) -> str:
        if frame.relation_value:
            topic = self._topic_from_phrase(frame.relation_value, prefer_preposition=False)
            if topic:
                return topic
        # Prefer a prepositional phrase because it usually names the place,
        # person or thing the user is talking about. Search clause by clause so
        # a phrase in one clause does not swallow the next clause.
        for clause in self._split_clauses(raw):
            for match in _PREPOSITION_PHRASE.finditer(clause):
                phrase = self._clean_phrase(match.group(1))
                phrase = _TIME_TAIL.sub("", phrase).strip()
                if self._is_time_or_pronoun(phrase):
                    continue
                if frame.emotion and self._overlaps_emotion(phrase, frame.emotion):
                    continue
                topic = self._topic_from_phrase(phrase, prefer_preposition=False)
                if topic:
                    return topic
        if frame.object and not (frame.emotion and self._overlaps_emotion(frame.object, frame.emotion)):
            topic = self._topic_from_phrase(frame.object, prefer_preposition=False)
            if topic:
                return topic
        if frame.subject and normalise(frame.subject) not in {"i", "we", "you"}:
            topic = self._topic_from_phrase(frame.subject, prefer_preposition=False)
            if topic:
                return topic
        return ""

    def _overlaps_emotion(self, phrase: str, emotion: str) -> bool:
        phrase_words = self._content_words(phrase)
        emotion_words = self._content_words(emotion)
        return bool(phrase_words) and phrase_words <= emotion_words

    def _topic_from_phrase(self, phrase: str, *, prefer_preposition: bool = True) -> str:
        phrase = self._clean_phrase(phrase)
        phrase = _TIME_TAIL.sub("", phrase).strip()
        if not phrase:
            return ""
        if prefer_preposition:
            matches = list(_PREPOSITION_PHRASE.finditer(phrase))
            if matches:
                phrase = self._clean_phrase(matches[-1].group(1))
        # If the phrase still contains a place/person preposition, use its
        # complement: "a long day at work" -> "work".  Temporal preposition
        # phrases ("on weekends") are not topics.
        preposition = re.search(r"\b(?:about|with|at|in|on|from|for|to)\s+([^,.!?;]+)$", phrase)
        if preposition and not self._is_time_or_pronoun(preposition.group(1)):
            phrase = self._clean_phrase(preposition.group(1))
        words = [
            w for w in re.findall(r"[A-Za-z0-9']+", phrase)
            if w.casefold() not in _STOP_WORDS
        ]
        if not words:
            return ""
        # Prefer the final content word; retain one modifier if it is short and
        # not itself a time word (e.g. "long day" -> "long day", "cinema").
        if len(words) >= 2 and len(words[-2]) <= 8 and words[-2].casefold() not in _STOP_WORDS:
            candidate = f"{words[-2]} {words[-1]}"
        else:
            candidate = words[-1]
        # Restore a meaningful determiner/possessive from the original phrase.
        if re.search(r"\bthe\s+" + re.escape(candidate) + r"\b", phrase, re.I):
            candidate = "the " + candidate
        elif re.search(r"\b(?:my|our)\s+" + re.escape(candidate) + r"\b", phrase, re.I):
            candidate = "your " + candidate
        return candidate

    def _opinion_text(self, frame: ConversationFrame, meaning) -> str:
        """Keep the user's actual proposition, minus the framing verb."""
        text = frame.text.strip().rstrip(".!?")
        # Remove an opinion frame while retaining its complement and any modal:
        # "I think we should reduce car use" -> "you should reduce car use".
        text = re.sub(
            r"^\s*(?:i|we)\s+(?:really\s+|honestly\s+|personally\s+)?"
            r"(?:think|believe|feel|reckon|suppose|guess)\s+(?:that\s+)?",
            "", text, flags=re.I,
        )
        text = self._to_second_person(text).strip(" ,;:")
        if text:
            return text
        return self._proposition_text(meaning, frame)

    def _proposition_text(self, meaning, frame: ConversationFrame) -> str:
        props = list(getattr(meaning, "propositions", []) or [])
        if props:
            prop = props[-1]
            arguments = getattr(prop, "arguments", {}) or {}
            parts = [frame.subject or arguments.get("agent", "you")]
            predicate = getattr(prop, "predicate", "")
            if predicate:
                parts.append(predicate)
            for key in ("patient", "location", "attribute"):
                value = arguments.get(key)
                if value:
                    parts.append(str(value))
                    break
            text = " ".join(p for p in parts if p).strip()
            if text:
                return self._to_second_person(text).rstrip(".")
        if frame.event:
            return frame.event
        return ""

    # ------------------------------------------------------------------
    # language helpers
    # ------------------------------------------------------------------

    def _split_clauses(self, text: str) -> list[str]:
        # Keep the split deliberately conservative; one main clause is enough
        # for a reflection and avoids inventing relations between clauses.
        return re.split(r"\s*(?:;|,\s*(?:and|but)|\band\b|\bbut\b)\s+", text)

    def _looks_like_event(self, clause: str) -> bool:
        words = re.findall(r"[a-z']+", clause.lower())
        if len(words) < 2:
            return False
        if self.lexicon is not None:
            for word in words:
                if any(m.pos in {"verb", "auxiliary", "modal"} for m in self.lexicon.matches(word)):
                    return True
        # Fallback: a word ending in a common verb inflection still signals a
        # predicate even when the lexicon has no entry for it.
        return any(re.search(r"(?:ed|ing|s)$", w) and len(w) > 3 for w in words)

    def _to_second_person(self, text: str) -> str:
        replacements = [
            (r"\bI'm\b", "you are"), (r"\bI've\b", "you have"),
            (r"\bI'll\b", "you will"), (r"\bI'd\b", "you would"),
            (r"\bI\b", "you"), (r"\bmy\b", "your"), (r"\bmine\b", "yours"),
            (r"\bme\b", "you"), (r"\bwe're\b", "you are"),
            (r"\bwe've\b", "you have"), (r"\bwe\b", "you"),
            (r"\bour\b", "your"), (r"\bours\b", "yours"), (r"\bus\b", "you"),
        ]
        result = text
        for pattern, replacement in replacements:
            result = re.sub(pattern, replacement, result, flags=re.I)
        return result

    def _clean_phrase(self, phrase: str) -> str:
        return re.sub(r"\s+", " ", phrase.strip(" ,.;:!?\"'"))

    def _is_time_or_pronoun(self, phrase: str) -> bool:
        normal = normalise(phrase)
        if not normal:
            return True
        if normal in {"it", "that", "this", "them", "him", "her", "me", "us"}:
            return True
        return bool(re.fullmatch(
            r"(?:today|tonight|yesterday|tomorrow|now|then|this morning|this afternoon|"
            r"this evening|last night|last week|last weekend|last month|last year|"
            r"weekends?|weekdays?|mornings?|afternoons?|evenings?|nights?|"
            r"this weekend|next weekend|every day|every week)",
            normal,
        ))

    def _content_words(self, text: str) -> set[str]:
        words = re.findall(r"[a-z0-9']+", (text or "").lower())
        return {w for w in words if w not in _STOP_WORDS and len(w) > 1}

    def _is_short_followup(self, frame: ConversationFrame) -> bool:
        words = frame.features.get("tokens", [])
        if len(words) > 5:
            return False
        # Why/how questions, and "what about it/that", are genuinely about the
        # previous turn. Other wh-questions introduce a new information request.
        if frame.question_word in {"why", "how"}:
            return True
        if frame.question_word == "what" and any(w in words for w in ("it", "that", "this")):
            return True
        if set(words) & {"who", "what", "where", "when", "which", "whose", "why", "how"}:
            return False
        return bool(set(words) & {"it", "that", "this", "really", "and"}) or len(words) <= 2

    def _display(self, value: str) -> str:
        value = (value or "").strip()
        return value

    def _clause_display(self, clause: str) -> str:
        """Lower a leading determiner/pronoun so a reflected clause fits after
        a reporting frame ("...that she is happy"), while keeping proper nouns."""
        clause = (clause or "").strip()
        words = clause.split()
        if not words:
            return clause
        first = words[0]
        if first[:1].isupper() and first.lower() in {
            "the", "a", "an", "this", "that", "these", "those", "my", "your",
            "his", "her", "our", "their", "she", "he", "they", "we", "you",
        }:
            return clause[0].lower() + clause[1:]
        return clause

    def _cues(self, key: str) -> list[str]:
        if self.knowledge is not None:
            try:
                return self.knowledge.cues(key)
            except Exception:
                return []
        return []

    def _reply(self, key: str, **values: Any) -> str:
        """Dispatch a named discourse move to the composition layer.

        The table routes a move to a clause-composition method; it contains no
        sentences.  See ``wordgen/wording.py`` for the wording itself.
        """
        if self.wording is None:
            return ""
        wording = self.wording
        topic = values.get("topic") or "it"
        emotion = values.get("emotion") or ""
        moves = {
            "preference_followup_likes": lambda: wording.ask("enjoy", topic),
            "preference_followup_dislikes": lambda: wording.ask("bother", topic),
            "preference_followup_wants": lambda: wording.ask("goal"),
            "preference_followup_bought": lambda: wording.ask("finding", topic),
            "preference_followup_studies": lambda: wording.ask("study", topic),
            "topic_followup": lambda: wording.ask("explore", topic),
            "emotion_negative": lambda: wording.emotion(emotion, -1),
            "emotion_positive": lambda: wording.emotion(emotion, 1),
            "emotion_neutral": lambda: wording.emotion(emotion, 0),
            "emotion_followup_topic": lambda: wording.ask("happened", topic),
            "emotion_followup": lambda: wording.ask("happened"),
            "event_reflect": lambda: wording.reflect_event(values.get("event") or ""),
            "event_general_followup": lambda: wording.ask("explore", "that"),
            "event_emotion_followup": lambda: wording.ask("feeling"),
            "event_topic_followup": lambda: wording.ask("detail", topic),
            "event_followup": lambda: wording.ask("experience"),
            "opinion_reflect": lambda: wording.reflect_opinion(values.get("proposition") or ""),
            "opinion_acknowledgement": lambda: wording.acknowledge_opinion(),
            "opinion_followup": lambda: wording.ask("reason"),
            "self_state": lambda: wording.self_description(),
            "followup_recall": lambda: wording.acknowledge_topic(topic),
            "followup_why": lambda: wording.ask("concern"),
            "question_topic_unknown": lambda: wording.uncertainty(topic=topic),
            "question_topic_next": lambda: wording.ask("knowledge", topic),
            "statement_reflect": lambda: wording.acknowledge_event(values.get("clause") or ""),
            "statement_followup": lambda: wording.ask("explore", "that"),
            "topic_acknowledgement": lambda: wording.acknowledge_topic(topic),
            "answer_pending": lambda: wording.answer_pending(values.get("phrase") or "", topic),
            "answer_bare": lambda: wording.acknowledge_bare(values.get("word") or "yes"),
        }
        move = moves.get(key)
        return move() if move else ""

    def _compose(
        self,
        parts: list[str],
        frame: ConversationFrame,
        confidence: float,
        move: str,
    ) -> ConversationReply:
        clean = []
        for part in parts:
            part = (part or "").strip()
            if part and part not in clean:
                clean.append(part)
        text = " ".join(clean)
        if text and text[-1] not in ".!?":
            text += "."
        text = text[:1].upper() + text[1:] if text else text
        return ConversationReply(
            text=text,
            confidence=confidence,
            features={
                "source": "conversation frame",
                "conversation_move": move,
                "topic": frame.topic,
                "event": frame.event,
                "emotion": frame.emotion,
                "relation": frame.relation,
                "grounded": bool(frame.topic or frame.event or frame.emotion or frame.relation),
            },
        )
