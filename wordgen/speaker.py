"""Rule-governed sentence generation with statistical word choice.

This module is the engine's mouth.  It does not retrieve sentences: every
utterance is assembled from a clause specification by English grammar rules
(auxiliary order, do-support, negation placement, pronoun/particle order,
subject-verb agreement, question inversion, participles, punctuation), and
every emitted word is a token whose probability the n-gram predictor computes.

Two things decide the surface wording:

* the grammatical rules below decide which tokens are *licensed*; and
* the predictor chooses between licensed alternatives (for example "like" or
  "want", "as though" or "like", "say" or "discuss") by scoring each complete
  candidate sentence with its counted token statistics.

Nothing here is a stored reply.  A clause specification is a tree of
grammatical roles plus the grounded content the symbolic layers supplied, so
the same rules produce new sentences whenever the content changes.

No neural network, no language model and no external service is involved.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Sequence

from .morphology import Morphology
from .predictor import BOS, TokenPredictor, tokenise_for_prediction

_PRONOUN_FEATURES: dict[str, tuple[int, str]] = {
    "i": (1, "singular"),
    "you": (2, "plural"),
    "he": (3, "singular"),
    "she": (3, "singular"),
    "it": (3, "singular"),
    "we": (1, "plural"),
    "they": (3, "plural"),
    "there": (3, "singular"),
}

# Objects that must come before a phrasal particle ("carry it out").
_PARTICLE_FRONT_OBJECTS = {"it", "them", "me", "us", "him", "her", "that", "this"}

# A short clause-initial determiner or pronoun is lowered when it is embedded
# after a complementiser ("You mentioned that the dog …").
_LOWERABLE_INITIALS = {
    "the", "a", "an", "this", "that", "these", "those", "my", "your", "his",
    "her", "its", "our", "their", "she", "he", "they", "we", "you", "it",
    "if", "when", "while", "after", "before", "because", "although", "though",
    "since", "unless", "until", "as", "once", "whether",
}


def lower_initial(text: str) -> str:
    """Lower a leading determiner/pronoun, but keep proper nouns capitalised."""
    words = text.split()
    if not words:
        return text
    if words[0].casefold() in _LOWERABLE_INITIALS:
        return text[0].lower() + text[1:]
    return text


@dataclass
class ClauseSpec:
    """The grammatical description of one clause.

    ``verb`` is a lemma and is inflected by the rules.  ``predicate`` carries
    ready-made predicate text taken from grounded content (a capability
    description or a relation label), and ``embedded_text`` carries a grounded
    clause.  Both are content, not wording of the reply itself.
    """

    verb: str = ""
    predicate: str = ""
    subject: str = ""
    person: int = 0
    number: str = ""
    tense: str = "present"
    modal: str = ""
    negation: bool = False
    perfect: bool = False
    progressive: bool = False
    particle: str = ""
    adverbs: str = ""
    objects: tuple[str, ...] = ()
    complement: str = ""
    tail: str = ""
    front: str = ""
    complementiser: str = ""
    embedded: "ClauseSpec | None" = None
    embedded_text: str = ""
    kind: str = "declarative"          # declarative | wh | yesno | imperative
    wh: str = ""
    word: str = ""                     # a single-word utterance such as yes/no


@dataclass
class Sentence:
    """One finished sentence and its terminal punctuation."""

    text: str = ""
    terminator: str = "."
    kind: str = "declarative"


@dataclass
class Spoken:
    """A generated utterance and the statistical evidence for its words."""

    text: str = ""
    tokens: list[str] = field(default_factory=list)
    steps: list[tuple[str, float]] = field(default_factory=list)
    choices: list[dict] = field(default_factory=list)

    @property
    def mean_logprob(self) -> float:
        if not self.steps:
            return 0.0
        return sum(math.log(max(probability, 1e-9)) for _, probability in self.steps) / len(self.steps)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "tokens": len(self.tokens),
            "mean_logprob": round(self.mean_logprob, 4),
            "alternatives": [
                {"purpose": choice.get("purpose", ""), "candidates": len(choice.get("candidates", []))}
                for choice in self.choices
            ],
            # Keep very small probabilities visible (rounding to six decimals
            # would report an unseen but licensed token as exactly zero).
            "words": [{"token": token, "probability": float(f"{max(probability, 1e-12):.6g}")}
                      for token, probability in self.steps],
        }


class Speaker:
    """Realise clause specifications as grammatical English."""

    def __init__(self, predictor: TokenPredictor, lexicon=None, morphology: Morphology | None = None) -> None:
        self.predictor = predictor
        self.lexicon = lexicon
        self.morphology = morphology or Morphology()
        self.last_choices: list[dict] = []
        self.last_spoken: Spoken | None = None
        # Sentences spoken recently.  Repeating the exact same sentence when
        # the grammar offers another licensed wording is avoided, so a
        # conversation does not sound like a loop.
        self.recent: list[str] = []

    # ------------------------------------------------------------------
    # public composition helpers
    # ------------------------------------------------------------------

    def clause(self, **fields) -> ClauseSpec:
        return ClauseSpec(**fields)

    def word(self, token: str) -> Sentence:
        """A one-word or fixed-form utterance (an interjection, yes or no)."""
        return Sentence(text=token, terminator=".", kind="declarative")

    def echo(self, text: str) -> Sentence:
        """Present grounded content (a value, a definition, a list entry)."""
        return Sentence(text=(text or "").strip(), terminator="", kind="declarative")

    def sentence(self, spec: ClauseSpec) -> Sentence:
        kind = self._kind(spec)
        terminator = "?" if kind in {"wh", "yesno"} else "."
        return Sentence(text=self._clause_text(spec), terminator=terminator, kind=kind)

    def coordinate(self, first: ClauseSpec, second: ClauseSpec, connector: str = "but") -> Sentence:
        text = f"{self._clause_text(first)}, {connector} {self._clause_text(second)}"
        kind = self._kind(second)
        return Sentence(text=text, terminator="?" if kind in {"wh", "yesno"} else ".", kind=kind)

    def pick(self, specs: Sequence[ClauseSpec], purpose: str = "") -> ClauseSpec:
        """Choose the licensed wording whose tokens are most probable."""
        specs = list(specs)
        if len(specs) == 1:
            return specs[0]
        texts = [self.sentence(spec).text for spec in specs]
        scores = [self.predictor.sequence_logprob(text) for text in texts]
        recent = set(self.recent)
        # Prefer a licensed wording that has not just been spoken, so a
        # conversation does not repeat itself word for word.
        fresh = [index for index, text in enumerate(texts) if self._norm_text(text) not in recent]
        best = max(fresh or range(len(specs)), key=lambda index: scores[index])
        self.last_choices.append({
            "purpose": purpose,
            "candidates": texts,
            "scores": [round(score, 3) for score in scores],
            "chosen": texts[best],
        })
        return specs[best]

    def choose(self, alternatives: Sequence[Sequence[Sentence]], purpose: str = "") -> list[Sentence]:
        """Choose among alternative *utterances* by their token probability."""
        options = [list(alternative) for alternative in alternatives if alternative]
        if not options:
            return []
        if len(options) == 1:
            return options[0]
        texts = [self._render(option) for option in options]
        scores = [self.predictor.sequence_logprob(text) for text in texts]
        recent = set(self.recent)
        fresh = [index for index, text in enumerate(texts) if self._norm_text(text) not in recent]
        best = max(fresh or range(len(options)), key=lambda index: scores[index])
        self.last_choices.append({
            "purpose": purpose,
            "candidates": texts,
            "scores": [round(score, 3) for score in scores],
            "chosen": texts[best],
        })
        return options[best]

    def compose(self, *sentences: Sequence[Sentence] | Sentence) -> Spoken:
        """Join sentences into one utterance and score every token."""
        flat: list[Sentence] = []
        for item in sentences:
            if item is None:
                continue
            if isinstance(item, Sentence):
                flat.append(item)
            elif isinstance(item, Sequence):
                flat.extend(sentence for sentence in item if isinstance(sentence, Sentence))
        text = self._render(flat)
        spoken = Spoken(text=text, tokens=tokenise_for_prediction(text), choices=list(self.last_choices))
        spoken.steps = self._score_tokens(spoken.tokens)
        self.last_spoken = spoken
        for sentence in flat:
            rendered = self._norm_text(self._render([sentence]))
            if rendered:
                self.recent.append(rendered)
        self.recent = self.recent[-24:]
        return spoken

    @staticmethod
    def _norm_text(text: str) -> str:
        return re.sub(r"\s+", " ", (text or "").strip().rstrip(".!?").casefold())


    def _render(self, sentences: Sequence[Sentence]) -> str:
        parts: list[str] = []
        for sentence in sentences:
            text = " ".join((sentence.text or "").split())
            if not text:
                continue
            if sentence.terminator:
                text = text.rstrip(".!?")
            if text[:1].islower():
                text = text[0].upper() + text[1:]
            if sentence.terminator:
                text = text + sentence.terminator
            elif text[-1] not in ".!?":
                text = text + "."
            parts.append(text)
        return " ".join(parts).strip()

    # ------------------------------------------------------------------
    # grammatical realisation
    # ------------------------------------------------------------------

    @staticmethod
    def _kind(spec: ClauseSpec) -> str:
        """A clause with a question word is a wh-question."""
        if spec.kind == "declarative" and spec.wh:
            return "wh"
        return spec.kind

    def _clause_text(self, spec: ClauseSpec) -> str:
        if spec.word:
            return spec.word
        person, number = self._features(spec)
        aux, main = self._verb_group(spec, person, number)
        rest = [item for item in spec.objects if item]
        before_verb = [spec.adverbs] if spec.adverbs else []
        predicate_parts: list[str] = []
        if spec.predicate:
            predicate_parts.append(spec.predicate)
        elif main:
            predicate_parts.append(main)
            if spec.particle:
                if rest and rest[0].strip().casefold() in _PARTICLE_FRONT_OBJECTS:
                    predicate_parts.extend([rest[0], spec.particle])
                    rest = rest[1:]
                else:
                    predicate_parts.append(spec.particle)
        complement = spec.complement.rstrip(" .")
        if complement:
            rest.append(complement)
        if spec.tail:
            rest.append(spec.tail)
        pieces: list[str] = []
        if spec.front:
            pieces.append(f"{spec.front},")
        joiner = self._join
        if spec.kind == "imperative":
            pieces.extend(before_verb)
            pieces.extend(predicate_parts)
            pieces.extend(rest)
            pieces.extend(self._embedded_tokens(spec))
            return joiner(pieces)
        if self._kind(spec) in {"wh", "yesno"}:
            if not aux and spec.subject:
                # A finite lexical verb in a question needs do-support.
                aux = [self._do(person, number, spec.tense)]
                predicate_parts = [spec.verb or spec.predicate] + ([spec.particle] if spec.particle else [])
            if self._kind(spec) == "wh" and spec.wh:
                pieces.append(spec.wh)
            if aux:
                pieces.append(aux[0])
            if spec.subject:
                pieces.append(spec.subject)
            pieces.extend(aux[1:])
            pieces.extend(before_verb)
            pieces.extend(predicate_parts)
            pieces.extend(rest)
            pieces.extend(self._embedded_tokens(spec))
            return joiner(pieces)
        if spec.subject:
            pieces.append(spec.subject)
        pieces.extend(aux)
        pieces.extend(before_verb)
        pieces.extend(predicate_parts)
        pieces.extend(rest)
        pieces.extend(self._embedded_tokens(spec))
        return joiner(pieces)

    @staticmethod
    def _join(pieces: Sequence[str]) -> str:
        """Join pieces, attaching comma-initial material to the previous word."""
        text = ""
        for piece in pieces:
            piece = (piece or "").strip()
            if not piece:
                continue
            if not text:
                text = piece
            elif piece.startswith(","):
                text = text.rstrip() + piece
            else:
                text = f"{text} {piece}"
        return re.sub(r"\s+", " ", text).strip()

    def _embedded_tokens(self, spec: ClauseSpec) -> list[str]:
        pieces: list[str] = []
        if spec.complementiser:
            pieces.append(spec.complementiser)
        if spec.embedded is not None:
            pieces.append(self._clause_text(spec.embedded))
        elif spec.embedded_text:
            pieces.append(lower_initial(spec.embedded_text.strip()))
        return pieces

    def _features(self, spec: ClauseSpec) -> tuple[int, str]:
        text = (spec.subject or "").strip().casefold()
        known = _PRONOUN_FEATURES.get(text)
        person = spec.person or (known[0] if known else 3)
        if spec.number:
            number = spec.number
        elif known:
            number = known[1]
        else:
            words = text.split()
            last = words[-1] if words else ""
            plural = bool(last) and last.endswith("s") and not last.endswith(("ss", "us", "is"))
            number = "plural" if plural or " and " in f" {text} " else "singular"
        return person, number

    def _verb_group(self, spec: ClauseSpec, person: int, number: str) -> tuple[list[str], str]:
        """Return the auxiliary chain and the main-verb form."""
        if spec.kind == "imperative":
            return [], spec.verb
        if spec.predicate:
            if spec.modal:
                return [self._negated_modal(spec.modal) if spec.negation else spec.modal], ""
            return [], ""
        if spec.modal:
            return [self._negated_modal(spec.modal) if spec.negation else spec.modal], spec.verb
        if spec.perfect:
            aux = [self._have(person, number, spec.tense)]
            if spec.negation:
                aux.append("not")
            if spec.progressive:
                aux.append(self.morphology.past_participle("be"))
                return aux, self.morphology.present_participle(spec.verb)
            return aux, self.morphology.past_participle(spec.verb)
        if spec.progressive:
            aux = [self._be(person, number, spec.tense)]
            if spec.negation:
                aux.append("not")
            return aux, self.morphology.present_participle(spec.verb)
        if spec.verb == "be":
            aux = [self._be(person, number, spec.tense)]
            if spec.negation:
                aux.append("not")
            return aux, ""
        if spec.negation:
            return [self._do(person, number, spec.tense), "not"], spec.verb
        return [], self._finite(spec.verb, person, number, spec.tense)

    def _finite(self, verb: str, person: int, number: str, tense: str) -> str:
        if tense == "past":
            return self.morphology.past_tense(verb)
        if person == 3 and number == "singular":
            return self.morphology.third_person(verb)
        return verb

    @staticmethod
    def _negated_modal(modal: str) -> str:
        return "cannot" if modal == "can" else f"{modal} not"

    @staticmethod
    def _be(person: int, number: str, tense: str) -> str:
        singular = number == "singular"
        if tense == "past":
            return "was" if (person == 1 and singular) or (person == 3 and singular) else "were"
        if person == 1 and singular:
            return "am"
        return "are" if number == "plural" else "is"

    @staticmethod
    def _have(person: int, number: str, tense: str) -> str:
        if tense == "past":
            return "had"
        return "has" if person == 3 and number == "singular" else "have"

    @staticmethod
    def _do(person: int, number: str, tense: str) -> str:
        if tense == "past":
            return "did"
        return "does" if person == 3 and number == "singular" else "do"

    # ------------------------------------------------------------------
    # token scoring
    # ------------------------------------------------------------------

    def _score_tokens(self, tokens: Sequence[str]) -> list[tuple[str, float]]:
        """Compute the predictor's probability for every emitted token."""
        steps: list[tuple[str, float]] = []
        window: list[str] = []
        width = self.predictor.order - 1
        for token in tokens:
            context = tuple(window[-width:]) if width else ()
            if len(context) < width:
                context = tuple([BOS] * (width - len(context)) + list(context))
            probability, _ = self.predictor._probability(context, token.casefold())
            steps.append((token, probability))
            window.append(token.casefold())
        return steps
