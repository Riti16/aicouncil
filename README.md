# AI Council

Specialised AI agents argue a decision from opposed perspectives, then an independent
Judge rules on the quality of the arguments and evidence, not on a vote count.

| Agent | Role |
|---|---|
| The Optimist | builds the strongest honest case for acting |
| The Skeptic | finds failure modes and untested assumptions |
| The Economist | tests financial feasibility and opportunity cost |
| The Customer | asks whether real users need it, pay for it and keep using it |
| The Judge | weighs claims by their support and issues the verdict |

Built on LangGraph with structured outputs. Runs for free on **OpenRouter's free models**
(default `nvidia/nemotron-3.5-super-vl:free`) or the **Gemini** free tier
(`gemini-4-hydrogen`), and also on **Claude** (`claude-opus-5-5`). Design,
state schema and the plan for Phases 2–4: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

**Status:** Phases 1–4 are built: framing → web research → independent opening
statements → cross-examination and revision → Judge, an evaluation harness that compares
the council with single-agent baselines, and a web interface to watch it all.

## Setup

Requires Python 3.10+.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

Set a key for at least one provider:

| Provider | Free limits | Get a key | Variable |
|---|---|---|---|
| OpenRouter (`:free` models) | 20 requests/min, 50/day | openrouter.ai → Keys → Create Key | `OPENROUTER_API_KEY` |
| Gemini free tier | about 5 requests/min, 20/day per model | aistudio.google.com → Get API key | `GEMINI_API_KEY` |
| Claude | paid | console.anthropic.com | `ANTHROPIC_API_KEY` |

```bash
export OPENROUTER_API_KEY=<paste your key here>
export GEMINI_API_KEY=<paste your key here>   # optional: enables web research
```

With several keys set, the council uses OpenRouter, then Gemini, then Claude (override with
`--provider`). When the council runs on OpenRouter and a Gemini key is set, the web-research
step uses Gemini's Google Search, because web search is not free on OpenRouter.

See which models your key can use (for OpenRouter: the free ones, and whether each supports
strict JSON-schema output):

```bash
.venv/bin/ai-council --list-models
```

## Run

```bash
.venv/bin/ai-council "Should I launch a subscription-based AI productivity startup?"
```

Options: `--context-file notes.md` for background (budget, market, constraints),
`--out run.json` for the full run record (every claim, position, verdict and per-call
telemetry), `--member-effort` / `--judge-effort` to trade depth for cost,
`--model` to change model.

On a free-tier Gemini key add `--rpm 5`: the free tier allows about 5 requests per
minute, and the council paces its calls to fit. A rate-limited call also waits as long
as Google asks and retries; an exhausted daily quota fails immediately with a clear message.

Before an OpenRouter run the CLI shows how many free requests are left today and refuses to
start if a full run would not fit. `--judge-model` lets the Judge use a different (for
example larger) model than the members.

A default run makes about 15 model calls: framing, research, four opening statements,
four cross-examinations, up to four revisions, and the Judge. `--rounds 2` allows a
second debate round (it only runs if positions are still moving); `--rounds 0` skips the
debate; `--no-research` skips web search. The report footer shows the debate statistics,
tokens, estimated cost and wall time.

From Python:

```python
from ai_council import run_council
result = run_council("Should we rewrite the billing service in Go?", context=open("notes.md").read())
print(result.verdict.label, result.verdict.recommendation)
```

## Test

```bash
.venv/bin/python -m pytest
```

Tests run offline against a scripted LLM.

## Web interface

```bash
export OPENROUTER_API_KEY=<paste your key here>   # optional: without a key the page is replay-only
.venv/bin/ai-council-web                          # then open http://127.0.0.1:8000
```

Ask a question and watch the council work: each member's opening position, the
cross-examination on the debate floor, who conceded what, how positions moved, and the
Judge's verdict. **Replay** re-runs any saved session in the browser without using quota.
The **Evaluation** tab shows the results of `ai-council-eval` runs.

## Evaluate

`ai-council-eval` compares four systems on the same decisions: a single call (`single`), a
single call told to argue four perspectives (`deliberate`), the council without debate
(`council_no_debate`), and the full council (`council`). A blind model grader scores each
output against a reference checklist; a report gives paired differences with confidence
intervals, plus cost and latency.

```bash
.venv/bin/ai-council-eval scenarios                         # the 12 built-in scenarios
.venv/bin/ai-council-eval plan --name pilot --scenarios s04-germany-survey
.venv/bin/ai-council-eval run --name pilot --scenarios s04-germany-survey
.venv/bin/ai-council-eval grade --name pilot --grader-provider openrouter --grader-model google/gemma-4-31b-it:free --pairwise council,single
.venv/bin/ai-council-eval report --name pilot              # runs/eval/pilot/report.md
```

Every command can be rerun: finished work is skipped, and when a daily free quota runs out
the run pauses and continues the next day. Use a grader from a different model family than
the arms. Before trusting the model grader, `review-export` writes a blinded sheet for a
person to score and `review-import` reports how well the grader agreed with them.
