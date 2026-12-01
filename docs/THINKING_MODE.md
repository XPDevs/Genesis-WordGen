# Genesis-SPT-7.0: inspectable reasoning mode

Genesis is a conventional Python rule-based language engine, not a neural
language model. Its **decision trace** displays the observable operations the
program performs: parse status, detected intent, extracted propositions,
retrieved knowledge records, dialogue facts considered, the next-token estimate,
how the reply was generated, and the validation result.

## Use it

Interactive mode:

- Run `./chat.sh`
- `/think on` displays the trace first, followed by the final answer.
- `/think off` hides the trace.
- `/predict <text>` prints the ranked next-token estimates for a fragment.
- `/continue <text>` extends text one token at a time.
- `/model` prints the model's size and the last wording decision.

Single query:

- `python main.py --show-reasoning "What is a knowledge graph?"` prints the
  trace and then the answer.
- `python main.py --json "What is a knowledge graph?"` returns the same
  information as JSON, including every generated word with its probability.
- `python main.py --predict "I would like to"` prints the next-token
  distribution with the probability and context size behind each candidate.
- `python main.py --continue "A knowledge graph is" --tokens 12` extends text
  token by token, reporting each decision.

## The token-prediction stage

The trace's `token prediction` stage is the interesting one for understanding
how a reply is produced:

- it reports how many tokens and sentences the statistical model counted;
- it lists the top next-token candidates after the user's turn, with their
  probabilities and how much context supported each one;
- it reports that the reply was generated word by word, how many tokens it
  contains and how many wording choices were made;
- it reports the mean log-probability of the reply.

The reply is not retrieved. Where the grammar licenses alternative structures
or verbs, each candidate sentence is scored with the counted statistics and the
most probable is spoken. The chosen wording and the scores of the alternatives
are recorded, so a wording decision can be inspected rather than guessed at.

## What the trace is — and is not

The trace is auditable and evidence-oriented. It shows what rules and data
sources the program reports using, which facts were retrieved, and whether the
answer had support in the loaded knowledge. It is not a dump of private
free-form chain-of-thought, and it should not be read as proof that the engine
fully understands a sentence. Confidence values are heuristic component scores,
not calibrated probabilities.

## Current limits

- The parser and semantic interpreter cover a limited subset of English.
- The knowledge corpus is curated and finite; an absent concept cannot be
  reliably defined.
- The statistical model counts the project's own text and a corpus generated
  from its grammar. It ranks plausible wording; it cannot reason about facts.
- Passing tests verifies the tested behaviours, not unrestricted conversation.
- A composed sentence can still be shallow or awkward even when it is
  grammatically valid, especially when the user's own phrase is awkward.
