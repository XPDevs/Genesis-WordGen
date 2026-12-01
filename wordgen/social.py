"""Conversational rituals: small talk, names, recaps, repair and continuation.

These are the parts of a conversation that are about the conversation itself
rather than about the world: greeting someone back, saying what you are, asking
someone's name and remembering it, summarising what has been discussed,
repeating yourself, and carrying on when asked for more.

Nothing here is a stored exchange.  Each ritual recognises a *kind* of turn and
composes its answer from the same clause grammar as every other reply, using
the live conversation state (the current topic, the user's name, the last
answer, the assistant's pending question).  The generated wording is therefore
new on every turn.
"""

from __future__ import annotations

import re
from typing import Any

from .conversation import ConversationReply

# Name introductions are the only place the engine stores something a person
# says about themselves beyond the extracted dialogue facts.
_NAME_SET = re.compile(
    r"\b(?:my name is|call me|i am called|i'm called)\s+([A-Za-z][A-Za-z'’-]{0,30})",
    re.I,
)

_FAREWELL = re.compile(
    r"^(?:bye|bye bye|goodbye|good bye|see you(?: later| soon)?|see ya|"
    r"good night|night night|take care|catch you later|i'm off|i am off)\b"
)

_TIME_GREETING = re.compile(r"^(?:good )?(morning|afternoon|evening)\b")

_HOW_ARE_YOU = re.compile(
    r"\b(?:how are you(?: doing)?|how's it going|how is it going|how are things|"
    r"what's up|whats up|are you (?:okay|ok|all right|alright))\b"
)

_PROGRAM = re.compile(
    r"\b(?:are you (?:a )?(?:robot|human|person|real|alive|conscious|sentient)"
    r"|do you (?:sleep|eat|dream|breathe))\b"
)

_ORIGIN = re.compile(r"\b(?:where are you from|where do you live|where are you based)\b")

_NAME_ASK = re.compile(r"\b(?:what(?:'s| is) my name|do you know my name|who am i)\b")

_RECAP = re.compile(
    r"\b(?:what (?:were|are) we (?:talking|discussing|speaking) about|"
    r"what have we (?:talked|discussed|been talking) about|what was the topic|"
    r"remind me what we)\b"
)

_REPEAT = re.compile(
    r"\b(?:what did you (?:just )?say|say that again|repeat (?:that|it|yourself)|come again)\b"
)

_MORE = re.compile(
    r"^(?:tell me more(?: about (.+))?|go on|continue|carry on|more|"
    r"elaborate(?: on that)?|expand(?: on that)?|and)\b"
)

_HELP = re.compile(r"\b(?:can|could|would) you help me\b|\bi need help\b|\bhelp me\b")

_BACKCHANNEL = re.compile(
    r"^(?:ok|okay|k|right|i see|sure|mm+|hmm+|yeah|yep|yup|cool|fair enough|"
    r"makes sense|that makes sense|interesting|alright|all right|indeed|got it|"
    r"i understand)\b[.!]?$"
)

_BARE_ANSWER = {"yes", "yeah", "yep", "no", "nope", "not really", "maybe"}

# Pronouns that refer to the previous topic rather than naming a new one.
_ANAPHORS = {"it", "that", "this", "them", "those", "these"}


def _display_term(term: str) -> str:
    term = (term or "").strip()
    if not term or term.isupper() or (term[0].isupper() and term[1:].islower()):
        return term
    return term[0].upper() + term[1:]


class SocialEngine:
    """Compose the conversational rituals from live dialogue state."""

    def __init__(self, wording, knowledge=None) -> None:
        self.wording = wording
        self.knowledge = knowledge

    # ------------------------------------------------------------------
    # dispatch
    # ------------------------------------------------------------------

    def reply(self, text: str, lower: str, tokens: list[str], context=None,
              frame: Any = None) -> ConversationReply | None:
        raw = (text or "").strip()
        clean = re.sub(r"[.!?]+$", "", raw.casefold()).strip()
        if not clean:
            return None

        # Ending the conversation.
        if _FAREWELL.match(clean):
            return self._reply("farewell", self.wording.farewell(), 0.95)

        # Time-of-day greeting, e.g. "good morning".
        greeting = _TIME_GREETING.match(clean)
        if greeting:
            return self._reply("greeting_time", self.wording.greeting_for(greeting.group(1)), 0.95)

        # Questions about the assistant as a conversational partner.  These
        # never claim feelings, a body or a history.
        if _HOW_ARE_YOU.search(clean):
            return self._reply("small_talk", self.wording.small_talk(), 0.9)
        if _PROGRAM.search(clean):
            return self._reply("program_identity", self.wording.program_identity(), 0.9)
        if _ORIGIN.search(clean):
            return self._reply("origin", self.wording.origin(), 0.9)

        # Naming.
        name = _NAME_SET.search(raw)
        if name:
            person = name.group(1).strip(" .,'’")
            person = person[:1].upper() + person[1:]
            if context is not None:
                context.user_name = person
            return self._reply("name_introduction", self.wording.name_intro(person), 0.9,
                               grounded=person)
        if _NAME_ASK.search(clean):
            known = getattr(context, "user_name", "") if context is not None else ""
            if known:
                return self._reply("name_recall", self.wording.name_known(known), 0.9, grounded=known)
            return self._reply("name_unknown", self.wording.name_unknown(), 0.85)

        # Conversation about the conversation.
        if _RECAP.search(clean):
            topics = self._recap_topics(context)
            if topics:
                return self._reply("recap", self.wording.recap(topics), 0.9, grounded=True)
            return self._reply("recap_empty", self.wording.no_topics(), 0.8)
        if _REPEAT.search(clean):
            previous = getattr(context, "last_response", "") if context is not None else ""
            if previous:
                return self._reply("repeat", self.wording.repeat(previous), 0.9, grounded=True)
            return self._reply("repeat_empty", self.wording.no_topics(), 0.6)

        # Continuation: elaborate on the concept in focus, or say honestly that
        # the knowledge file has nothing more.
        more = _MORE.match(clean)
        if more:
            target = (more.group(1) or "").strip() if more.lastindex else ""
            target = target or self._focus(context, frame)
            return self._more(target)

        if _HELP.search(clean):
            return self._reply("help_offer", self.wording.help_offer(), 0.85)

        # A bare acknowledgement keeps the floor open without pretending it is
        # a new topic.
        if _BACKCHANNEL.match(clean):
            pending = getattr(context, "pending_question", "") if context is not None else ""
            if not (pending and clean in _BARE_ANSWER):
                return self._reply("backchannel", self.wording.backchannel(), 0.8)
        return None

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _more(self, target: str) -> ConversationReply:
        if not target or target.casefold() in _ANAPHORS:
            context_topic = ""
            return self._reply("more", self.wording.more_general(), 0.75)
        record = self.knowledge.resolve(target) if self.knowledge is not None else None
        if record:
            details = "; ".join(
                f"{key.replace('_', ' ')}: {value}"
                for key, value in (record.get("properties") or {}).items()
            )
            parents = record.get("is_a", [])
            text = self.wording.elaborate(
                _display_term(record["term"]),
                record["definition"],
                parents[0] if parents else "",
                details,
            )
            return self._reply("elaborate", text, 0.9, grounded=True)
        return self._reply("elaborate_unknown", self.wording.elaborate_unknown(target), 0.6)

    @staticmethod
    def _focus(context, frame) -> str:
        topic = getattr(frame, "topic", "") if frame is not None else ""
        if topic:
            return topic
        if context is not None:
            return getattr(context, "focus", "") or ""
        return ""

    @staticmethod
    def _recap_topics(context, limit: int = 4) -> list[str]:
        if context is None:
            return []
        topics = []
        for topic in getattr(context, "topics", []) or []:
            cleaned = (topic or "").strip()
            if not cleaned or cleaned.casefold() in _ANAPHORS:
                continue
            if cleaned.casefold() in {t.casefold() for t in topics}:
                continue
            topics.append(cleaned)
        return topics[-limit:]

    def _reply(self, move: str, text: str, confidence: float, *,
               grounded: bool = False) -> ConversationReply:
        return ConversationReply(
            text=(text or "").strip(),
            confidence=confidence,
            features={
                "source": "conversation state",
                "conversation_move": move,
                "grounded": bool(grounded),
            },
        )
