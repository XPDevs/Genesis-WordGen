"""Context management for multi-turn interaction."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from .dialogue_knowledge import DialogueKnowledge


_NAME_PATTERN = re.compile(
    r"\b(?:my name is|call me|i am called|i'm called)\s+([A-Za-z][A-Za-z'’-]{0,30})",
    re.I,
)


def last_question(response: str) -> str:
    """Return the final question in a reply, or an empty string."""
    parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", response or "") if part.strip()]
    for part in reversed(parts):
        if part.endswith("?"):
            return part
    return ""


@dataclass
class Utterance:
    text: str
    role: str
    parse: Any = None
    meaning: Any = None
    intent: Any = None


@dataclass
class DialogueState:
    history: list[Utterance] = field(default_factory=list)
    user_facts: list[Any] = field(default_factory=list)
    entities: dict[str, dict[str, Any]] = field(default_factory=dict)
    topics: list[str] = field(default_factory=list)
    focus: str | None = None
    last_subject: str | None = None
    last_predicate: str | None = None
    last_object: str | None = None
    turn_count: int = 0
    session_id: str = ""
    knowledge: DialogueKnowledge = field(default_factory=DialogueKnowledge)
    # Most recent conversational interpretation. Stored as a generic object so
    # this module does not need to import the conversation analyser.
    last_frame: Any = None
    frames: list[Any] = field(default_factory=list)
    # Discourse state used by the conversational rituals: the last answer, the
    # question the assistant is waiting on, and anything the user has said
    # about themselves.
    last_response: str = ""
    pending_question: str = ""
    pending_topic: str = ""
    user_name: str = ""
    replies: list[str] = field(default_factory=list)

    def remember_frame(self, frame: Any) -> None:
        """Record the current turn's conversational frame for follow-ups."""
        if frame is None:
            return
        self.last_frame = frame
        self.frames.append(frame)
        topic = self._topic_of(frame)
        if topic and (not self.topics or self.topics[-1].casefold() != topic.casefold()):
            self.topics.append(topic)
        event = getattr(frame, "event", "")
        if event:
            self.last_object = event

    def finish_turn(self, user_text: str, response: str, frame: Any = None) -> None:
        """Record what the exchange leaves behind for the next turn.

        This is what makes follow-ups possible: the focus topic, the user's
        name, the last answer (so it can be repeated) and the question the
        assistant is waiting on (so a short reply can be read as an answer to
        it rather than as a new topic).
        """
        self.last_response = response or ""
        self.replies.append(response or "")
        if len(self.replies) > 20:
            del self.replies[0]
        match = _NAME_PATTERN.search(user_text or "")
        if match:
            person = match.group(1).strip(" .,'’")
            self.user_name = person[:1].upper() + person[1:]
        topic = self._topic_of(frame)
        if topic:
            self.focus = topic
            if not any(existing.casefold() == topic.casefold() for existing in self.topics):
                self.topics.append(topic)
            if len(self.topics) > 12:
                del self.topics[0]
        question = last_question(self.last_response)
        self.pending_question = question
        # A question is only "about" the topic if it actually mentions it; a
        # generic "Do you want to talk about it?" does not.
        self.pending_topic = ""
        if question and topic:
            topic_words = set(re.findall(r"[a-z0-9']+", topic.casefold()))
            question_words = set(re.findall(r"[a-z0-9']+", question.casefold()))
            if topic_words & question_words:
                self.pending_topic = topic

    def _topic_of(self, frame: Any) -> str:
        """The topic worth carrying forward, excluding names and actions."""
        topic = (getattr(frame, "topic", "") or "").strip() if frame is not None else ""
        if not topic:
            return ""
        if self.user_name and topic.casefold() == self.user_name.casefold():
            return ""
        if getattr(frame, "relation", "") == "wants":
            return ""
        return topic

    def add(self, utterance: Utterance) -> None:
        self.history.append(utterance)
        self.turn_count += 1
        if utterance.role == "user":
            self.knowledge.learn(utterance.text)
        if utterance.meaning and utterance.role == "user":
            for p in getattr(utterance.meaning, "propositions", []):
                self.user_facts.append(p)
                if p.arguments.get("agent"):
                    self.last_subject = p.arguments["agent"]
                if p.predicate:
                    self.last_predicate = p.predicate
                if p.arguments.get("patient") or p.arguments.get("location") or p.arguments.get("attribute"):
                    self.last_object = p.arguments.get("patient") or p.arguments.get("location") or p.arguments.get("attribute")
                for k, v in getattr(p, "arguments", {}).items():
                    self.entities[v] = {"role": k}

    def recent(self, n: int = 5) -> list[Utterance]:
        return self.history[-n:]

    def summary(self) -> dict[str, Any]:
        frame = self.last_frame
        return {
            "turn_count": self.turn_count,
            "last_subject": self.last_subject,
            "last_predicate": self.last_predicate,
            "last_object": self.last_object,
            "entities": list(self.entities.keys()),
            "topics": self.topics,
            "known_user_propositions": len(self.user_facts),
            "explicit_dialogue_facts": len(self.knowledge.facts),
            "focus_entity": self.knowledge.focus_entity,
            "dialogue_facts": self.knowledge.snapshot(),
            "conversation_kind": getattr(frame, "kind", ""),
            "conversation_topic": getattr(frame, "topic", ""),
            "conversation_event": getattr(frame, "event", ""),
            "conversation_emotion": getattr(frame, "emotion", ""),
            "pending_question": self.pending_question,
            "user_name": self.user_name,
            "last_response": self.last_response,
        }
