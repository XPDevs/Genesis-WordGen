# What equals one parameter here?

A short answer, then the arithmetic and the measurements.

## In a transformer

One **parameter** is one learned floating-point weight. It sits in a matrix or a
vector, it is adjusted by gradient descent so that the model's prediction error
falls, and on its own it has no meaning a person can read. GPT-2 small has about
124 million of them; GPT-3 has 175 billion.

## In Genesis-SPT-7.0

There is no gradient descent, no weight matrix and no learned floating-point
number. The smallest unit that is *estimated from data, updated as more text is
seen, and directly changes what is predicted* is:

> **one stored count for a (context → next token) pair.**

For example, the entry `("what", "do", "you", "enjoy") → "most" : 3` is one
learned unit. It is not a weight: it is an integer frequency. But it plays the
same role in generation that a weight plays in a network — it is the evidence
that makes one continuation more likely than another. Deleting it changes the
model; adding text changes it.

So, for the statistical model:

| Quantity | Value (this build) |
| --- | --- |
| Learned units (counted context→token cells) | **about 2.75 million** |
| Distinct contexts | about 1.58 million |
| Vocabulary types | about 4,290 |
| Counted tokens | about 1.55 million in 222,000 sentences |
| Contexts counted | 1 to 4 tokens (5-gram), discount 0.9 |
| Possible bigram cells (vocabulary²) | 12,446,784 |
| GPT-2 small weights | 124,000,000 |
| Share of GPT-2 | **about 2.2%** |
| Ratio | GPT-2 has about **45×** more parameters |

That is the comparison the program prints in `/model` and in the `--json`
`capacity` field. The numbers change as the session adds text, because counting
never stops.

## Did the scale-up make it smarter?

Measured, not asserted. The model was trained on corpora generated from the same
grammar and evaluated on 250 held-out sentences produced with a different random
seed and excluded from training. Perplexity is the average branching factor: lower
is better.

| Model | Learned units | Held-out perplexity |
| --- | --- | --- |
| 6,000 sentences, 4-gram, discount 0.75 | 131,006 | 60.47 |
| 60,000 sentences, 4-gram, discount 0.75 | 585,463 | 36.74 |
| 110,000 sentences, 5-gram, discount 0.9 (earlier build) | 1,527,800 | **33.51** |

So the same counting mechanism predicts held-out text about **45% better** than
the previous scale, and the counted table is about **26× larger**. The extra
context is not free: a 4-gram model at the same 110,000-sentence scale scores
32.54 on this test, about 3% better than the 5-gram, because a four-token
context is more often repeated than a five-token one. The 5-gram was kept
because it carries the larger counted table and longer context; the difference
is small and is reported rather than hidden.

## The other "parameters" in the project

A transformer's parameter count excludes its tokeniser vocabulary; here, most
stored information is not statistical at all, so it is fairer to count the
hand-authored capacity separately:

| Component | Unit | Count |
| --- | --- | --- |
| Word inventory (`data/british-words.txt`) | one surface form | 101,668 |
| Knowledge records (`data/genesis-knowledge.jsonl`) | one curated concept record | 840 |
| Grammar specification (`how-sentences-are-formed`) | one rule or example | 108 rules |
| Dialogue lexicon | one relation/cue form | ~740 |
| Wording functions (`wordgen/wording.py`) | one communicative function | ~45 |
| Statistical model (normal session) | one counted (context, token) cell | about 2,752,000 |
| Statistical model (portable experimental file) | one counted (context, token) cell | about 11,748,000 |

Those hand-authored units behave more like architecture, hyperparameters and
program constants than like weights: they are written by a person, not fitted by
an optimiser. Counting every stored unit together — about 2.75 million cells +
101,668 word forms + 840 knowledge records + ~850 lexicon and grammar entries —
gives roughly 2.86 million units, about **43×** fewer than GPT-2 small's weights.

## Why the comparison is only approximate

- A weight is a real number with a learned value; a count is an integer with an
  observed value. One weight can encode a subtle feature; one count encodes a
  frequency.
- A transformer shares every weight across all contexts. Here each count belongs
  to one context; generalisation comes only from the backoff recursion.
- The model has no layers, no attention, no embeddings and no training loop. Its
  "training" is counting and its "checkpoint" is a table of integers.
- Capacity is not capability: 1.5 million counts cannot store what 124 million
  weights store. That is why the engine answers only where its rules and curated
  knowledge support an answer, and says so when they cannot.

The honest summary: **one parameter ≈ one counted continuation**, this model now
has about 1.5 million of them, and a small modern LLM still has about eighty
times more capacity of a fundamentally different kind.
