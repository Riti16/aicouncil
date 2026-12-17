# AI Council

Four AI models argue about your decision, and a fifth one judges. You make the call.

![AI Council](docs/images/start.jpg)

[![tests](https://github.com/Riti16/aicouncil/actions/workflows/tests.yml/badge.svg)](https://github.com/Riti16/aicouncil/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

You ask a question like *"Should we replace our support team with an AI agent?"*. An
Optimist, a Skeptic, an Economist and a Customer each answer it on their own, then challenge
each other's claims and answer the challenges. Plain Python code checks the numbers. A Judge
reads what held up and gives a verdict. It runs on your computer, in your browser, on free
AI models.

I made it for a talk, *The AI Council: Agents That Debate Before They Decide*. Most of the
code was written by an AI coding assistant (Claude Code). I decided what to build, read the
results and tested them. Treat it as a demo to learn from, not a finished product, and check
its advice before you act on it.

## Quick start

Install [uv](https://docs.astral.sh/uv/) once. It installs Python and the project for you.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows, in PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then run:

```bash
uvx --from git+https://github.com/Riti16/aicouncil ai-council
```

The first run takes about a minute. Your browser opens at `http://127.0.0.1:8000`.

- **No key:** click **Replay** to watch a recorded session. It costs nothing.
- **Your own question:** get a free key at [openrouter.ai/keys](https://openrouter.ai/keys),
  click **API keys** and paste it. The page walks you through it.
- **Web research (optional):** add a free Gemini key from
  [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

Keys stay in the local server's memory. They are never saved to disk or logged, and the
server only listens on your own computer. Stop it with `Ctrl+C`.

## How a session works

1. **Frame.** The question is restated neutrally, with the real options (including doing
   nothing) and the assumptions hidden in how it was asked.
2. **Research** (optional). A web search builds a shared list of evidence that everyone cites.
3. **Opening statements.** The four members answer at the same time, without seeing each
   other, so nobody copies anyone.
4. **Cross-examination.** Each member challenges one to three specific claims made by the others.
5. **Answer and revise.** Each member concedes, partly concedes or pushes back on every
   challenge it got, then updates its position. A member can only change its stance by naming
   the challenge that convinced it.
6. **Verdict.** The Judge rules on the evidence, not by counting votes: GO, CONDITIONAL GO,
   NO GO or NEED MORE INFORMATION, with risks, next steps and what would change its mind.

The page shows it all as it happens. At the top, a summary of where the members ended up,
then one card per member:

![The four members](docs/images/council.jpg)

The debate: who challenged whom and how they answered. On the right, where each member
stands, and whether the debate moved them:

![The debate](docs/images/debate.jpg)

The Judge's verdict, with the full reasoning folded underneath:

![The verdict](docs/images/verdict.jpg)

These screenshots replay the bundled sample. It was recorded before members ran on different
models, so every card shows the same one.

## The council

| Member | Argues for | Free model |
|---|---|---|
| Optimist | the strongest honest case for doing it | `google/gemma-4-31b-it:free` |
| Skeptic | how it fails, and the weakest assumptions | `z-ai/glm-5.3:free` |
| Economist | costs, revenue, payback, what it costs to wait | `nvidia/nemotron-3-ultra-550b-a55b:free` |
| Customer | the people who would buy, use or live with it | `meta/muse-ember-1.1:free` |
| Judge | nobody: weighs what held up | `nvidia/nemotron-3.5-super-vl:free` |

Each member runs on a different model so they don't all share the same blind spots. The
Economist gets a large reasoning model because it does the most maths. Free models are often
busy, so:

- A model OpenRouter reports as down is skipped before the session starts.
- If a member's model fails, it tries the other free models on its list, then the Judge's.
  Its card shows the switch, e.g. ~~gemma-4-31b-it~~ → nemotron-3.5-super-vl.
- If the Judge's model fails, a backup takes over (`MAIN_BACKUP_MODELS`).
- A reply that takes more than 6 minutes is given up and the next model is tried.
Untick **Mix AI models** to run everyone on one model. The list is `MIXED_MEMBER_MODELS` in
[`config.py`](src/ai_council/config.py).

Every claim is labelled fact, assumption, prediction or opinion. Every claim and challenge gets
an id from the code, so a challenge has to hit a real claim, and a citation has to point at real
evidence. Rules like these are checked in code, not just asked for in a prompt.

## The numbers

When a decision depends on numbers, the models supply the inputs and plain Python does the
maths. These tools make no model requests and give the same answer every time.

- **Decision model.** The outcome as a small formula, e.g. `visitors * uplift * margin - cost`,
  with a low, likely and high value for each input.
- **Data checks.** For a survey or an A/B test you give: the margin of error, a p-value, and
  how big a sample you would need.
- **Simulation.** 10,000 scenarios from each member's estimates: the chance it pays off, and
  the range of likely outcomes.
- **Sensitivity.** Which input moves the outcome most, and the break-even value of each.

The outcome is always something where more is better, like savings or profit. A cost
outcome is not simulated, because "the chance it pays off" would come out backwards. The
results become evidence (`N-1`, `N-2`, …) that members cite and the Judge sees.

## What it's good for

The council helps when one confident answer is not enough:

- a number that looks too good, like *"85% of 40 followers said they'd buy"*;
- a question that might rest on a wrong premise;
- costs, payback and break-even;
- trade-offs where upside, risk, money and people pull different ways;
- big choices that are hard to undo;
- decisions where you need to show your reasoning to someone else.

It is not worth it for facts, maths with one right answer or anything urgent. A session makes
about 14 times the requests of a single answer and takes a few minutes.

## Does it beat a single AI?

That is the open question, so the page measures it on your own question. Leave **Grade against
a single AI** ticked and, while the council works, a single AI answers the same question. A
separate grader model writes a checklist before seeing any answer, then grades both answers
blind. The result is in the **Evaluation** tab. Two checks keep it fair:

- **The single AI gets 3 tries.** One model asked several times, with its most common answer
  taken, is a strong baseline. The council has to beat that, not one lucky or unlucky answer.
- **Did the debate help?** The Judge also rules on the opening statements alone, as if there had
  been no debate. Both rulings are graded, so you see what the debate itself added.

There is also a benchmark you run from the terminal. It has scenarios with hand-written
checklists, some with a planted flaw, and it compares four systems:
- a single answer;
- a single answer told to argue four sides;
- the council without debate;
- the full council.

It was run with every role on Claude Sonnet 5.5, on 7 kinds of problem:
- a false premise;
- a hidden legal blocker;
- numbers that contradict each other;
- pressure to agree;
- a deal-breaker buried in a long brief;
- ten angles at once;
- a plain trade-off.

**The single answer matched or beat the council every time.** It caught every planted flaw,
and in a blind head-to-head it won 3, tied 1 and lost none. The council used about 12 times
the tokens. Its members gave way to every challenge, fully or in part, and the Judge's summary
dropped points a single answer kept.

Two rules now address that:
- a member may give way only to an error it can name;
- the Judge must keep every point that survived the debate.

A retest on the two scenarios where the Judge had dropped points went better:
- the council covered more of the checklist (83% → 92%, and 70% → 80%);
- both head-to-heads moved from losses to ties.

It still did not beat the single answer, and it cost the same 12 times the tokens. Two runs
prove little.

So far the council's edge has shown up only with weaker models. On the free models, the
debate caught one member overstating savings about 7 times over. The details are in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Free limits

OpenRouter's free models allow 20 requests a minute and 50 a day. The daily count resets at
midnight UTC.

| What you run | Requests |
|---|---|
| Council, one debate round | 14 |
| Council, no debate | 6 |
| Grading against a single AI | +10 (+9 with no debate) |

So that is 2 graded sessions a day, or 3 without grading. The page shows how many requests
you have left. If a session won't fit, it doesn't start, and it tells you when the requests
come back. Replays are always free. Only `:free` models are ever used.

## In the terminal

```bash
uv tool install git+https://github.com/Riti16/aicouncil    # once, for the short command
ai-council ask "Should we rewrite our monolith as microservices?"
```

| Command | What it does |
|---|---|
| `ai-council` | open the page (`--port`, `--no-browser`) |
| `ai-council ask "..."` | run one session and print the report (`--rounds 0` for no debate, `--context-file notes.md`) |
| `ai-council models` | list the free models your key can use |
| `ai-council eval ...` | the benchmark: `scenarios`, `plan`, `run`, `grade`, `report` |

In the terminal every member runs on one model. With a Claude subscription, `--provider claude-code`
runs it on Claude Sonnet through your signed-in `claude` command. There is no API key, and it
counts against your plan's usage limits:

```bash
claude auth login                                          # once
ai-council ask "Should we open a second cafe?" --provider claude-code
```

Or from Python:

```python
from ai_council import run_council

result = run_council("Should our coffee shop open a second location?",
                     context="Profit is $60k a year and the owner works 50 hours a week.")
print(result.verdict.label, result.verdict.recommendation)
```

## Code

```
src/ai_council/
  agents/specs.py   the four members, as data (a new member is one new entry)
  agents/roles.py   Framer, Researcher, member, Judge
  prompts.py        every instruction the models get
  schemas.py        the forms the models fill in
  graph.py          the session as a LangGraph flowchart
  tools/            the number tools (no AI)
  llm/              OpenRouter, Gemini and Claude clients, rate limits, retries
  eval/             the benchmark and the live grading
  web/              the server and the page (plain HTML, CSS and JavaScript)
tests/              run offline with a scripted fake model, no keys needed
```

The session is a [LangGraph](https://github.com/langchain-ai/langgraph) graph. The four
members run in parallel, and each only sees what it is allowed to see at that step. Every
model answer fills in a fixed form, so the code can check ids, citations and the debate rules.
The design is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```bash
git clone https://github.com/Riti16/aicouncil && cd aicouncil
uv run --extra dev pytest     # the tests
uv run ai-council             # your working copy
```

Settings, all optional: `OPENROUTER_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY` (paid),
and `AI_COUNCIL_HOME` for where sessions are saved (default `~/.ai-council`).

## Limitations

- Free models are weaker than paid ones. They sometimes break the format; the code repairs it
  or asks again.
- Members concede too easily. In the recorded sessions, 3 of 49 answers to a challenge pushed
  back; the rest conceded in full or in part.
- Free models are often busy. In the first two live tests, most members' own models were
  rate-limited or refused the request, and so were all the grader's, so grading never ran.
  Every step now has backup models, and the steps that can't be skipped (framing, the Judge,
  grading) wait a minute and try again if every model is busy. A session can still switch
  models a lot, and each switch can cost a free request.
- The council's advantage is not proven. It needs many more graded questions.
- The simulation is only as good as its inputs, and a model writes the formula.
- One live session at a time, to protect the small free quota.

## License

[MIT](LICENSE)
