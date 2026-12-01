"""British English language engine package.

A rule-based language engine built from the project's existing knowledge:
- data/british-words.txt (word inventory)
- data/how-sentences-are-formed (grammar specification)
- data/genesis-knowledge.jsonl (concepts and capabilities)

No LLMs, neural networks, or external AI APIs are used.
"""

__version__ = "1.8.0"
__author__ = "Genesis"

from .lexicon import Lexicon, LexicalEntry, LexicalMatch
from .grammar import Grammar, Parser, ParseResult, Sign
from .tokeniser import tokenise, Token
from .morphology import Morphology
from .semantics import SemanticEngine, MeaningRepresentation
from .context import DialogueState, Utterance
from .intent import IntentClassifier, Intent
from .reasoning import Reasoner, ReasoningResult
from .planner import Planner, ResponsePlan
from .realiser import Realiser, RealisedUtterance
from .validator import Validator, ValidationResult
from .engine import Engine, EngineResult
from .knowledge import KnowledgeBase
from .predictor import (
    TokenPredictor,
    Prediction,
    Generation,
    PredictionReport,
    corpus_from_knowledge,
)
from .speaker import ClauseSpec, Sentence, Speaker, Spoken
from .wording import Wording

__all__ = [
    "Lexicon",
    "LexicalEntry",
    "LexicalMatch",
    "Grammar",
    "Parser",
    "ParseResult",
    "Sign",
    "tokenise",
    "Token",
    "Morphology",
    "SemanticEngine",
    "MeaningRepresentation",
    "DialogueState",
    "Utterance",
    "IntentClassifier",
    "Intent",
    "Reasoner",
    "ReasoningResult",
    "Planner",
    "ResponsePlan",
    "Realiser",
    "RealisedUtterance",
    "Validator",
    "ValidationResult",
    "Engine",
    "EngineResult",
    "KnowledgeBase",
    "TokenPredictor",
    "Prediction",
    "Generation",
    "PredictionReport",
    "corpus_from_knowledge",
    "ClauseSpec",
    "Sentence",
    "Speaker",
    "Spoken",
    "Wording",
]
