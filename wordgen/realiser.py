"""Grounded rule-based response planning and British English realisation.

This component deliberately avoids inventing facts. It uses current meaning and
explicit user-provided propositions in dialogue context; unsupported questions
receive a clear uncertainty response.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import re

from .lexicon import Lexicon
from .knowledge import KnowledgeBase
from .conversation import ConversationEngine, ConversationFrame

@dataclass
class RealisedUtterance:
    text: str
    confidence: float = 0.5
    features: dict[str, Any] = field(default_factory=dict)

class Realiser:
    def __init__(self, lexicon: Lexicon | None = None, knowledge_base: KnowledgeBase | None = None,
                 conversation: ConversationEngine | None = None, wording=None, social=None):
        self.lexicon = lexicon or Lexicon()
        self.knowledge_base = knowledge_base or KnowledgeBase()
        self.conversation = conversation or ConversationEngine(self.lexicon, self.knowledge_base)
        # The wording layer composes replies from clause grammar; nothing is
        # retrieved from a bank of sentences.
        self.wording = wording
        # Conversational rituals (small talk, names, recap, continuation).
        self.social = social

    def realise(self, plan, context=None, meaning=None, intent=None,
                frame: ConversationFrame | None = None) -> RealisedUtterance:
        action = getattr(plan, "action", "")
        name = getattr(intent, "name", "") if intent else ""
        tokens = [str(t).lower() for t in (getattr(intent, "slots", {}) or {}).get("tokens", [])]
        raw = (getattr(meaning, "source_text", "") or "").strip()
        lower = re.sub(r"[^a-z0-9' ]", "", raw.lower()).strip()
        frame = frame or self.conversation.analyse(raw, meaning, intent, context)

        def conversational() -> RealisedUtterance | None:
            reply = self.conversation.respond(frame, meaning=meaning, intent=intent, context=context)
            if reply is None or not reply.text.strip():
                return None
            return RealisedUtterance(reply.text, reply.confidence, reply.features)

        def with_follow_up(text: str, confidence: float, features: dict[str, Any]) -> RealisedUtterance:
            follow = self.conversation.follow_up(frame)
            if follow:
                text = text.rstrip() + " " + follow
            return RealisedUtterance(text, confidence, features)

        # Conversational rituals come before the information paths: "tell me
        # more", "say that again", "what were we talking about" and "how are
        # you" are about the conversation, not about the knowledge file.
        if self.social is not None:
            ritual = self.social.reply(raw, lower, tokens, context, frame)
            if ritual is not None and ritual.text.strip():
                return RealisedUtterance(ritual.text, ritual.confidence, ritual.features)

        # Query the loaded knowledge file before falling back to dialogue-only
        # behaviour. This is a general query interpreter: concepts and facts are
        # data records, while the reusable rules live in KnowledgeBase.
        if name in {"wh_question", "yes_no_question"} or raw.rstrip().endswith("?"):
            knowledge_answer = self.knowledge_base.answer(raw, context)
            if knowledge_answer:
                query_trace = getattr(self.knowledge_base, "last_query_trace", [])
                supported = any("supported knowledge/query procedure produced" in item for item in query_trace)
                return RealisedUtterance(knowledge_answer, .9 if supported else .55, {
                    "grounded": supported,
                    "source": "genesis-knowledge.jsonl" if supported else "knowledge uncertainty policy",
                    "knowledge_trace": query_trace,
                })

        # Summarise only explicit facts extracted from this session.
        if re.search(r"\bwhat do you know about me\b|\bwhat have i told you\b|\bwhat do you remember\b", lower):
            facts = getattr(getattr(context, "knowledge", None), "facts", []) if context else []
            if not facts:
                return RealisedUtterance(self.wording.no_user_facts(), .9, {"grounded": True})
            summaries = []
            for fact in facts[-12:]:
                if fact.relation == "has_measurement":
                    summaries.append(f"{fact.subject} has {fact.value} of {fact.property}")
                else:
                    label = getattr(getattr(context, "knowledge", None), "relation_labels", {}).get(fact.relation)
                    if label:
                        summaries.append(f"{label} {fact.value}")
                    else:
                        summaries.append(f"{fact.subject} {fact.relation.replace('_', ' ')} {fact.value}")
            return RealisedUtterance(self.wording.facts(summaries), .9, {"grounded": True})

        # Resolve general user-centred relations (preferences, purchases, study,
        # work and location) from dialogue facts rather than fixed answers.
        if name == "wh_question" and context and getattr(context, "knowledge", None):
            relation_fact = context.knowledge.answer_relation(raw)
            if relation_fact:
                statement = context.knowledge.relation_labels.get(relation_fact.relation, relation_fact.relation.replace("_", " "))
                return RealisedUtterance(
                    self.wording.recall_relation(statement, self._relation_object(relation_fact)),
                    .88, {"grounded": True, "source": relation_fact.source_text, "fact": relation_fact.to_dict()})

        # A short reply to the question the assistant just asked is an answer,
        # even when the parser reads the fragment as an imperative ("The
        # taste.").
        if name == "command" and getattr(frame, "kind", "") == "answer":
            answer = self.conversation.respond(frame, meaning=meaning, intent=intent, context=context)
            if answer is not None and answer.text.strip():
                return RealisedUtterance(answer.text, answer.confidence, answer.features)

        if name == "social":
            if any(t in tokens for t in self.knowledge_base.cues("gratitude")):
                return RealisedUtterance(self.wording.thanks(), .95)
            if any(t in tokens for t in self.knowledge_base.cues("apology")):
                return RealisedUtterance(self.wording.apology_received(), .9)
            return RealisedUtterance(self.wording.greeting(), .95)
        if lower in self.knowledge_base.cues("greetings"):
            return RealisedUtterance(self.wording.greeting(), .95)
        if name == "command" or action == "acknowledge_command":
            return RealisedUtterance(self.wording.cannot_comply(), .95)
        if name == "request" or action == "consider_request":
            return RealisedUtterance(self.wording.request_clarification(), .8)
        if name == "yes_no_question" or action == "answer_yes_no":
            # Do not claim human preferences or experiences.
            if re.search(r"\b(do|does|did|are|is|am|can|could|have|has|will|would) you\b", lower):
                preference_cues = self.knowledge_base.cues("personal_preference")
                if preference_cues and re.search(r"\b(?:" + "|".join(re.escape(x) for x in sorted(preference_cues, key=len, reverse=True)) + r")\b", lower):
                    return RealisedUtterance(self.wording.disclaim_preference(), .98)
            current = (getattr(meaning, "propositions", []) or [])
            if current and context:
                q = current[0]
                for fact in reversed(getattr(context, "user_facts", [])):
                    if self._same_proposition(q, fact):
                        return RealisedUtterance(self.wording.answer_yes_no(bool(fact.polarity), evidence=True), .9)
            return RealisedUtterance(self.wording.uncertainty_yes_no(), .95)
        if name == "wh_question" or action == "answer_question":
            slots = getattr(intent, "slots", {}) or {}
            wh = slots.get("wh_word", "")
            props = getattr(meaning, "propositions", []) or []
            # Answer measurements and properties from explicit dialogue facts.
            # The query term is derived from the question, not a stored response.
            if context and getattr(context, "knowledge", None):
                words = list(tokens)
                ignored = {"how", "much", "many", "what", "which", "is", "are", "was", "were", "do", "does", "did", "can", "could", "would", "will", "has", "have", "had", "the", "a", "an", "of", "for", "in", "on", "it", "this", "that", "my", "your", "i", "you", "we", "they", "he", "she"}
                query_terms = [w for w in words if w not in ignored and not w.isdigit()]
                query_property = " ".join(query_terms)
                knowledge = context.knowledge
                fact = knowledge.find_property(query_property)
                if fact is None and not query_property:
                    measurements = [f for f in knowledge.facts if f.relation == "has_measurement"]
                    if len(measurements) == 1:
                        fact = measurements[0]
                if fact is not None:
                    if fact.relation == "has_measurement":
                        property_name = fact.property or "that measurement"
                        return RealisedUtterance(
                            self.wording.recall_measurement(fact.subject, fact.value, property_name),
                            .92, {"grounded": True, "source": fact.source_text, "fact": fact.to_dict()})
                    return RealisedUtterance(
                        self.wording.recall_property(fact.subject, fact.value), .82,
                        {"grounded": True, "source": fact.source_text, "fact": fact.to_dict()})
            # Existing proposition-level retrieval handles event questions.
            predicate = self._normalise_predicate(props[0].predicate) if props else ""
            if context and predicate:
                matches = [f for f in getattr(context, "user_facts", []) if self._normalise_predicate(f.predicate) == predicate and f.polarity]
                if matches:
                    fact = matches[-1]
                    if wh == "who" and fact.arguments.get("agent"):
                        return RealisedUtterance(self.wording.answer_bare(fact.arguments["agent"]), .85, {"grounded": True})
                    if wh in {"what", "which"} and fact.arguments.get("patient"):
                        return RealisedUtterance(self.wording.answer_bare(fact.arguments["patient"]), .8, {"grounded": True})
                    if wh == "where" and fact.arguments.get("location"):
                        return RealisedUtterance(self.wording.answer_bare(fact.arguments["location"]), .8, {"grounded": True})
            reply = conversational()
            if reply is not None:
                return reply
            # Generalise from the nearest loaded concept rather than stopping
            # at a bare "I am not sure".
            generalised = self.knowledge_base.generalise_topic(raw or lower) if self.knowledge_base else None
            if generalised:
                return RealisedUtterance(generalised, .72, {"grounded": False, "generalisation": True})
            return RealisedUtterance(self.wording.uncertainty(), .95)
        if name == "assertion_opinion":
            reply = conversational()
            if reply is not None:
                return reply
            return RealisedUtterance(self.wording.acknowledge_opinion(), .8)
        if name == "statement":
            positive_cues = self.knowledge_base.cues("positive_emotion")
            difficult_cues = self.knowledge_base.cues("difficult_emotion")
            want_cues = self.knowledge_base.cues("want_or_need")
            learned = getattr(getattr(context, "knowledge", None), "facts", []) if context else []
            measurement_facts = [fact for fact in learned if fact.relation == "has_measurement" and fact.source_text == raw]
            if measurement_facts:
                fact = measurement_facts[-1]
                return RealisedUtterance(
                    self.wording.noted_measurement(fact.subject, fact.value, fact.property),
                    .88, {"grounded": True, "fact": fact.to_dict()})
            if not props_or_meaning(meaning):
                measurement_facts = [fact for fact in learned if fact.relation == "has_measurement"]
                if measurement_facts:
                    fact = measurement_facts[-1]
                    return RealisedUtterance(
                        self.wording.noted_measurement(fact.subject, fact.value, fact.property),
                        .88, {"grounded": True, "fact": fact.to_dict()})
                reply = conversational()
                if reply is not None:
                    return reply
                return RealisedUtterance(self.wording.unknown_message(), .8)
            relation_facts = [fact for fact in learned if fact.source_text == raw and fact.relation in context.knowledge.relation_labels] if context and getattr(context, "knowledge", None) else []
            preferred_relations = [fact for fact in relation_facts if fact.relation != "has_property"]
            if preferred_relations:
                fact = preferred_relations[-1]
                statement = context.knowledge.relation_labels.get(fact.relation, fact.relation.replace("_", " "))
                return with_follow_up(
                    self.wording.noted_relation(statement, self._relation_object(fact)),
                    .86, {"grounded": True, "fact": fact.to_dict()})
            # An emotion, opinion or event reflection uses the user's actual
            # words and the topic they introduced, rather than a stock reply.
            reply = conversational()
            if reply is not None:
                return reply
            if positive_cues and re.search(r"\b(?:i am|i'm)\s+(?:" + "|".join(re.escape(x) for x in sorted(positive_cues, key=len, reverse=True)) + r")\b", lower):
                return RealisedUtterance(self.wording.emotion("", 1, detailed=False), .85)
            if difficult_cues and re.search(r"\b(?:i am|i'm)\s+(?:" + "|".join(re.escape(x) for x in sorted(difficult_cues, key=len, reverse=True)) + r")\b", lower):
                return RealisedUtterance(self.wording.emotion("", -1, detailed=False), .85)
            if want_cues and re.search(r"\b(?:i )?(?:" + "|".join(re.escape(x) for x in sorted(want_cues, key=len, reverse=True)) + r")\b", lower):
                return RealisedUtterance(self.wording.acknowledge_goal(), .8)
            if relation_facts:
                fact = relation_facts[-1]
                statement = context.knowledge.relation_labels.get(fact.relation, fact.relation.replace("_", " "))
                return with_follow_up(
                    self.wording.noted_relation(statement, self._relation_object(fact)),
                    .86, {"grounded": True, "fact": fact.to_dict()})
            return RealisedUtterance(self.wording.acknowledge_statement(), .8)
        return RealisedUtterance(self.wording.unknown_message(), .65)

    def _relation_object(self, fact) -> str:
        """Render a relation's value grammatically.

        "I want to go home" stores the relation ``wants`` with the value
        "go home"; after "you want" that needs the infinitive marker.  A noun
        object ("I want tea") keeps its bare form.
        """
        value = getattr(fact, "value", "") or ""
        if getattr(fact, "relation", "") != "wants" or not value:
            return value
        first = value.split()[0]
        if self.lexicon is not None and any(
            match.pos == "verb" for match in self.lexicon.matches(first)
        ):
            return f"to {value}"
        return value

    @staticmethod
    def _normalise_predicate(value: str) -> str:
        word = (value or "").lower().strip()
        irregular = {"came": "come", "come": "come", "went": "go", "gone": "go", "saw": "see", "seen": "see", "was": "be", "were": "be", "is": "be", "are": "be", "has": "have", "had": "have", "did": "do", "done": "do", "chased": "chase", "liked": "like", "likes": "like", "rained": "rain", "rains": "rain", "read": "read"}
        if word in irregular:
            return irregular[word]
        if word.endswith("ied") and len(word) > 3:
            return word[:-3] + "y"
        if word.endswith("ed") and len(word) > 3:
            stem = word[:-2]
            return stem[:-1] if len(stem) > 2 and stem[-1] == stem[-2] else stem
        if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
            return word[:-1]
        return word

    def _same_proposition(self, a, b) -> bool:
        return (self._normalise_predicate(a.predicate) == self._normalise_predicate(b.predicate)
                and {k: self._norm(v) for k, v in a.arguments.items()} == {k: self._norm(v) for k, v in b.arguments.items()})

    @staticmethod
    def _norm(value):
        return re.sub(r"^(the|a|an)\s+", "", str(value).strip().lower())

def props_or_meaning(meaning):
    return meaning is not None and bool(getattr(meaning, "propositions", []))
