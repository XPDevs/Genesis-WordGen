"""Bootstrap the predictor's statistics from the engine's own grammar.

A statistical next-token model needs a lot of counted text in the register it is
asked to speak.  The project downloads nothing and keeps no bank of sentences,
so this module *generates* a corpus from the engine's own grammar and its own
lexical inventory: pronouns, determiners, nouns, verbs, adjectives, adverbs and
prepositions are combined by :class:`wordgen.speaker.Speaker` into grammatical
sentences across the constructions the engine actually uses.

That corpus is used only as counts for the predictor.  Nothing from it is ever
retrieved or returned as a reply: the speaker composes each turn's wording from
its clause specification, and the statistics merely decide between licensed
alternatives.  Duplicate sentences are removed, so the corpus contains no
repeated material, and the sampling is seeded, so every build is identical.

The scale is deliberate.  Millions of counted (context, token) cells give the
wording decisions much better evidence than a few thousand, which is what makes
the generated sentences more fluent and the choice between constructions more
reliable.  It is still counting, not learning weights: no gradient descent, no
neural network and no external service is involved.
"""

from __future__ import annotations

import random
import re

from .speaker import ClauseSpec, Speaker

# Fallback vocabulary, used if the lexicon is unavailable.  The real lists are
# taken from the loaded lexical data so the corpus grows with the word list.
_FALLBACK_NOUNS = (
    "question", "answer", "topic", "problem", "book", "plan", "idea", "reason",
    "example", "system", "person", "place", "day", "story", "message",
)
_FALLBACK_VERBS = (
    "have", "need", "want", "like", "know", "think", "understand", "find",
    "note", "answer", "ask", "discuss", "explain", "describe", "say", "tell",
    "help", "try", "look", "seem", "sound", "study", "learn", "use", "make",
    "give", "take", "mention", "compare", "provide", "contain", "read",
    "write", "check", "show", "keep", "change", "start", "stop", "share",
)
_FALLBACK_ADJECTIVES = (
    "clear", "difficult", "easy", "important", "interesting", "useful",
    "possible", "necessary", "simple", "complex", "correct", "relevant",
    "reliable", "ready", "helpful", "different", "similar", "available",
)
_FALLBACK_PLACES = ("at home", "at work", "in the office", "in the garden", "on the train")

_PRONOUNS = ("I", "you", "we", "they", "he", "she", "it")
_DETERMINERS = ("the", "a", "an", "my", "your", "our", "their", "his", "her", "this", "that", "some", "every")
_ADVERBS = ("already", "still", "really", "often", "sometimes", "usually", "always", "never", "soon", "now")
_PREPOSITIONS = ("at", "in", "on", "near", "under", "behind", "beside", "with", "for", "about", "after", "before")
_MODALS = ("can", "will", "would", "should", "could", "may")
_WH_WORDS = ("what", "why", "how", "where", "when", "which")

# Verbs that do not take a direct object in these frames; using them with one
# would produce ungrammatical text, and ungrammatical statistics are worse than
# missing statistics.
_INTRANSITIVE = {
    "go", "come", "arrive", "stay", "wait", "live", "work", "look", "seem",
    "sound", "matter", "happen", "sit", "stand", "run", "walk", "sleep",
    "listen", "die", "fall", "rise", "belong", "exist", "remain", "appear",
    "emerge", "occur", "belong",
}

_NORMALISE = re.compile(r"[^a-z0-9 ]+")


def _classes(speaker: Speaker) -> tuple[list[str], list[str], list[str], list[str]]:
    """Return nouns, verbs, adjectives and adverbs from the loaded lexicon."""
    lexicon = getattr(speaker, "lexicon", None)
    entries = list(getattr(lexicon, "entries", []) or [])

    def collect(pos: str, fallback: tuple[str, ...], minimum: int = 20) -> list[str]:
        words = sorted({str(entry.lemma) for entry in entries if getattr(entry, "pos", "") == pos})
        if len(words) < minimum:
            words = sorted(set(words) | set(fallback))
        return words

    nouns = collect("noun", _FALLBACK_NOUNS)
    verbs = [word for word in collect("verb", _FALLBACK_VERBS) if word not in {"be", "have", "do"}]
    adjectives = collect("adjective", _FALLBACK_ADJECTIVES)
    adverbs = collect("adverb", _ADVERBS, minimum=8)
    adverbs = [word for word in adverbs if word not in {"not", "never", "where", "when", "why", "how", "there"}]
    return nouns, verbs, adjectives, adverbs


def _article(noun: str) -> str:
    return "an" if noun[:1].casefold() in "aeiou" else "a"


def _noun_phrase(rng: random.Random, nouns: list[str], adjectives: list[str]) -> str:
    """A determiner phrase: \"the question\", \"an important idea\"."""
    determiner = rng.choice(_DETERMINERS)
    noun = rng.choice(nouns)
    if determiner == "a":
        determiner = _article(noun)
    elif determiner == "an":
        determiner = _article(noun)
    if rng.random() < 0.45:
        return f"{determiner} {rng.choice(adjectives)} {noun}"
    return f"{determiner} {noun}"


def _place(rng: random.Random, nouns: list[str]) -> str:
    """A prepositional phrase: \"at the station\", \"in the garden\"."""
    if rng.random() < 0.5:
        return rng.choice(_FALLBACK_PLACES)
    return f"{rng.choice(_PREPOSITIONS)} the {rng.choice(nouns)}"


def _subject(rng: random.Random, nouns: list[str], adjectives: list[str]) -> str:
    if rng.random() < 0.4:
        return rng.choice(_PRONOUNS)
    return _noun_phrase(rng, nouns, adjectives)


def _spec(rng: random.Random, nouns: list[str], verbs: list[str],
          adjectives: list[str], adverbs: list[str]) -> ClauseSpec:
    """Build one grammatical construction from the lexical classes."""
    subject = _subject(rng, nouns, adjectives)
    verb = rng.choice(verbs)
    obj = _noun_phrase(rng, nouns, adjectives)
    adjective = rng.choice(adjectives)
    adverb = rng.choice(adverbs) if rng.random() < 0.3 else ""
    frame = rng.randrange(12)
    if frame == 0:
        return ClauseSpec(subject=subject, verb=verb, objects=(obj,), adverbs=adverb)
    if frame == 1:
        return ClauseSpec(subject=subject, verb=verb, negation=True, objects=(obj,))
    if frame == 2:
        return ClauseSpec(subject=subject, modal=rng.choice(_MODALS), verb=verb, objects=(obj,))
    if frame == 3:
        return ClauseSpec(subject=subject, verb=verb, perfect=True, objects=(obj,))
    if frame == 4:
        return ClauseSpec(subject=subject, verb=verb, tense="past", objects=(obj,))
    if frame == 5:
        return ClauseSpec(subject=subject, verb=verb, progressive=True, objects=(obj,))
    if frame == 6:
        return ClauseSpec(subject=subject, verb=verb, objects=(obj,), tail=_place(rng, nouns))
    if frame == 7:
        return ClauseSpec(kind="wh", wh=rng.choice(_WH_WORDS), subject="you",
                          verb=verb, objects=(obj,))
    if frame == 8:
        return ClauseSpec(kind="yesno", subject="you", modal=rng.choice(_MODALS),
                          verb=verb, objects=(obj,))
    if frame == 9:
        return ClauseSpec(kind="imperative", verb=verb, objects=(obj,))
    if frame == 10:
        return ClauseSpec(subject=subject, verb="be", complement=adjective)
    return ClauseSpec(subject=subject, verb="seem", complement=adjective)


def bootstrap_documents(
    speaker: Speaker,
    *,
    max_sentences: int = 110_000,
    seed: int = 7,
) -> list[str]:
    """Return a deduplicated corpus of grammatical sentences for counting."""
    nouns, verbs, adjectives, adverbs = _classes(speaker)
    rng = random.Random(seed)
    seen: set[str] = set()
    documents: list[str] = []

    def add(sentence) -> None:
        text = (sentence.text if hasattr(sentence, "text") else str(sentence)).strip()
        if not text:
            return
        text = text[:1].upper() + text[1:]
        terminator = getattr(sentence, "terminator", ".") or "."
        if text[-1] not in ".!?":
            text += terminator
        key = _NORMALISE.sub("", text.casefold())
        if key in seen:
            return
        seen.add(key)
        documents.append(text)

    for word in ("hello", "yes", "no", "understood", "thanks", "sorry"):
        add(speaker.sentence(ClauseSpec(word=word, kind="declarative")))

    attempts = max_sentences * 4
    for _ in range(attempts):
        if len(documents) >= max_sentences:
            break
        add(speaker.sentence(_spec(rng, nouns, verbs, adjectives, adverbs)))
    return documents
