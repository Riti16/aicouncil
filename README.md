# AI Council

**Don't ask one AI for a decision. Convene a council.**

AI Council puts your decision in front of four AI specialists with deliberately opposed
points of view. They analyse it independently, then **cross-examine each other's
claims**, concede or defend, and revise their positions. An independent **Judge** then
rules on the strength of the evidence and reasoning, never by majority vote.

It runs in your browser, works with **free AI models**, and comes with an evaluation
harness that tests whether the council actually decides better than a single model.

[![tests](https://github.com/Riti16/aicouncil/actions/workflows/tests.yml/badge.svg)](https://github.com/Riti16/aicouncil/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

![The council at work](docs/images/council.jpg)

---

## Contents

- [Quick start](#quick-start)
- [Meet the council: the five roles](#meet-the-council-the-five-roles)
- [How a session works](#how-a-session-works)
- [The numbers: statistical tools](#the-numbers-statistical-tools)
- [Why this is not just five chatbots](#why-this-is-not-just-five-chatbots)
- [Getting a free API key](#getting-a-free-api-key)
- [Using it](#using-it)
- [Does the council actually decide better?](#does-the-council-actually-decide-better)
- [How it is built](#how-it-is-built)
- [Configuration](#configuration)
- [Development](#development)
- [Limitations and roadmap](#limitations-and-roadmap)
- [License](#license)

---

## Quick start

You need [uv](https://docs.astral.sh/uv/), a free tool that installs Python and the
project for you. You do not need to install Python yourself.

**1. Install uv** (once)

macOS or Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**2. Run the AI Council**

```bash
uvx --from git+https://github.com/Riti16/aicouncil ai-council
```

The first run downloads everything it needs (about a minute); after that it starts in
seconds. Your browser opens at `http://127.0.0.1:8000`.

> No `git` on your machine? Use the archive instead:
> `uvx --from https://github.com/Riti16/aicouncil/archive/refs/heads/main.zip ai-council`

**3. Watch a debate, then run your own**

- With no key at all, choose **Replay** to watch a recorded council session from start
  to finish.
- To ask your own question, click **API keys** (top right) and paste a free OpenRouter
  key. [Getting one](#getting-a-free-api-key) takes two minutes.

Stop the server with `Ctrl+C` in the terminal.

---

## Meet the council: the five roles

Four members argue the decision; the fifth judges it. Each member is an **advocate**
with a built-in lean, on purpose: each one is told that its value lies in what the
others are likely to miss, not in being balanced. Advocacy is not dishonesty, though:
every member is told to say so when the honest answer cuts against its usual lean.

| | Role | Job | Looks for | Its duty in the debate |
|---|---|---|---|---|
| 🟦 | **The Optimist**<br>*Opportunity Finder* | Build the strongest honest case for acting, and the concrete path by which it could succeed. | Underused advantages, tailwinds that make this viable now, cheap ways to test before committing, what has to go right and why that is plausible. | Challenge the most consequential **risk** claim: show where it is overstated, avoidable, or rests on an assumption that does not hold. |
| 🟧 | **The Skeptic**<br>*Critical Thinker* | Stress-test the decision: how it fails, and which untested assumptions it rests on, including ones hidden in how the question was asked. | Load-bearing assumptions, base rates of failure, failure modes and second-order effects, survivorship bias, ignored evidence. | Challenge the **strongest** claim in favour of acting, because that is where scrutiny changes the decision. |
| 🟩 | **The Economist**<br>*Financial Analyst* | Judge financial feasibility: costs, revenue, unit economics, capital needs, and the opportunity cost against the alternatives. | Price, margin, acquisition cost, retention, payback; bottom-up market sizing; easy-to-miss costs (for AI products, inference per user); which two or three variables the outcome hinges on. | Audit the **numbers**: any estimate that is unsupported, inconsistent, or would change the answer if it were off by a factor of two. |
| 🟨 | **The Customer**<br>*User Advocate* | Speak for the people who would buy, use or live with the outcome: do they need it, would they pay, would they still use it three months later? | How painful and frequent the problem is for a specific group, what they use today and what switching costs them, willingness to pay as shown by behaviour, what keeps them coming back. | Challenge claims about **what users want or will do**, especially ones based on stated interest or wishful thinking rather than observed behaviour. |
| ⚖️ | **The Judge**<br>*Decision Synthesiser* | Rule on the decision on its merits and give the decision-maker something to act on. | Which claims are actually supported, which challenges landed, who changed their mind and whether that was warranted, what the whole council missed. | Not an advocate. It **weighs evidence, not votes**: several members agreeing is not evidence on its own, and a lone member with the best-supported case should prevail. |

For decisions that are not about business (a job offer, a policy, a personal choice), the
same lenses apply: the Economist weighs the money, time and resources at stake, and the
Customer speaks for whoever is most affected.

Two helpers support the council but do not argue:

- **The Framer** restates the question neutrally, lists the real options (including
  doing nothing), and surfaces assumptions hidden in how it was asked, so that all four
  members argue about the same thing.
- **The Researcher** searches the web (optional, through Gemini's Google Search) and
  builds a shared **evidence ledger** (`E-1`, `E-2`, …) that members cite.

**Every member follows the same rules for claims.** Each claim is labelled `fact`,
`assumption`, `prediction` or `opinion`; facts cite the evidence ledger or are marked as
coming from the model's own memory; no invented statistics, studies or links.

---

## How a session works

```mermaid
flowchart TD
    Q([Your question]) --> F["Framer: restates the decision, options, hidden assumptions"]
    F --> R["Researcher: web evidence ledger (optional)"]
    R --> K["Data checks (code): how far your sample numbers can be trusted"]
    K --> O["Opening statements: Optimist, Skeptic, Economist and Customer, in parallel and independently"]
    O --> S["Simulation (code): scenarios and sensitivity from the members' estimates"]
    S --> X{"Another debate round?"}
    X -->|yes| C["Cross-examination: each member challenges specific claims of the others"]
    C --> V["Response and revision: each member concedes or rebuts, then updates its position"]
    V --> S
    X -->|"no: positions settled or round limit reached"| J["Judge: rules on evidence and reasoning"]
    J --> D(["Verdict, risks, next steps, and what would change the verdict"])
```

1. **Framing.** The question is restated precisely and neutrally. If the decision turns on
   numbers, the framer also writes a small decision model (see
   [the numbers](#the-numbers-statistical-tools)).
2. **Research** (optional). Web findings become numbered evidence items.
3. **Opening statements.** All four members answer **at the same time, without seeing
   each other**, so nobody anchors on someone else's view.
4. **Cross-examination.** Each member reads the others' positions and issues one to
   three challenges, each aimed at **one specific claim** (for example `SKE-2`), with a
   type (`counter_evidence`, `flawed_reasoning`, `unsupported_assumption`,
   `mislabelled_claim`, `missing_consideration`) and a severity.
5. **Response and revision.** Each member answers every challenge aimed at it, conceding,
   partially conceding or rebutting, then withdraws, narrows or adds claims. **A member
   may only change its stance by citing the challenge that persuaded it**; otherwise the
   change is flagged to the Judge.
6. **One round only.** The app allows a single debate round, so a session costs at most
   14 requests even if members change their positions; those changes go straight to the
   Judge, who decides whether each one was justified.
7. **The Judge** sees the evidence, final positions, withdrawn claims, the full exchange
   of challenges and replies, and how each member's stance moved. It returns a verdict
   (`GO`, `CONDITIONAL GO`, `NO GO` or `NEED MORE INFORMATION`), a ruling on the claims that
   mattered, risks with mitigations, next steps, and what would change its mind.

A real exchange from the bundled sample session:

> **The Optimist challenges `SKE-8`** (mislabelled claim, high severity): *"The
> margin-inversion claim rests on an unstated pricing architecture: flat subscription +
> unlimited AI usage. That is a choice the founder controls, not an inherent law of AI
> SaaS."*
>
> **The Skeptic partially concedes**, and narrows `SKE-8` to flat-rate, uncapped pricing.

![The debate floor](docs/images/debate.jpg)

**Reading the stance chart.** Every member picks one of five stances, from *Oppose*
("don't do it") to *Support* ("do it"). The filled dot shows where a member stands after
the debate; if it changed its mind, a hollow dot and a line show where it started. Under
the chart, one line per member says in plain words whether its stance changed and how
its confidence (0 = not sure at all, 1 = certain) moved, and a key explains the five
stances. In the sample below nobody changed stance, but the Optimist became less sure
(0.72 → 0.65) after the other three members challenged its pricing claim.

![Where each member stands](docs/images/stances.jpg)

---

## The numbers: statistical tools

Arguments about a decision often hide a disagreement about numbers: how many people will
sign up, how big the uplift really is. The council turns those numbers into something
everyone can check. **The models supply the inputs; plain Python code does the maths.** The
tools make **no model requests**, so a session still costs at most 14 requests, and with
the same inputs they always give the same results (fixed random seed).

| Tool | What it does | When it runs |
|---|---|---|
| **Decision model** | The framer writes the outcome that matters as a small formula over two to six inputs, each with a neutral low / likely / high range, e.g. `visitors * uplift * order_value * margin - build_cost`. Code checks the formula is plain arithmetic before anything runs it. | Once, in the framing step. Skipped for questions that are not about quantities ("should I dye my hair blue?"). |
| **Data checks** | For numbers you supply that come from a sample: a survey result gets a 95% confidence interval, its margin of error and the sample needed for ±5 points; an A/B test gets the difference with its confidence interval, a p-value, and the sample per group needed to detect a difference that size. | Right after research, before the opening statements, so members argue from checked data. |
| **Scenario simulation** (Monte Carlo) | Each member gives its own ranges for the inputs it has a view on. Code runs 10,000 scenarios per member, drawing every input from its range, and reports the chance that the outcome reaches the break-even point, the median and the middle 80% of outcomes, for each member and for all of them pooled. | After the opening statements, and again after the debate if any member changed a number. |
| **Sensitivity** (tornado) | Moves each input from the lowest to the highest value any member gave, holding the others at their middle values, and ranks the inputs by how far the outcome moves. It also finds the break-even value of each input. | With every simulation. |

The results join the evidence ledger as **computed facts** (`N-1`, `N-2`, …). Members can
cite them in their claims and challenges, revise their own estimates in the debate (which
reruns the simulation), and the Judge is told they are exact arithmetic on stated numbers:
they show what the numbers imply, not that the numbers are right. The page shows them in
**The numbers** panel: the chance it pays off with the spread of outcomes, the chance by
member, the inputs that matter most, every member's estimates, and the data checks.

---

## Why this is not just five chatbots

The common failure of multi-agent systems is several paragraphs that politely "build on"
each other. AI Council is built to prevent that, and the rules are enforced **in code**,
not only requested in prompts:

| Principle | How it is enforced |
|---|---|
| **Independent first opinions** | During opening statements each member receives only the question, framing and evidence. It cannot see the others' answers because it is never given them. |
| **Disagreement is about specific claims** | Every claim gets an ID assigned by the code. A challenge must target another member's existing claim; challenges at your own, withdrawn or non-existent claims are dropped. |
| **Facts are separated from guesses** | Claims are typed (fact, assumption, prediction, opinion). Citations to evidence that does not exist are removed. "User context" can only be cited if you actually gave context. |
| **Minds can change, for a reason** | Concessions withdraw or narrow claims (IDs stay stable and are never reused). A stance change must cite a challenge the member received, or it is flagged. |
| **No majority vote** | The Judge is told the members are advocates, not independent votes, and must rule claim by claim. It sees what was withdrawn and which challenges went unanswered. |
| **The debate stops when it is settled** | Extra rounds run only if a stance changed or a claim was withdrawn, amended or added. |

![The Judge's verdict](docs/images/verdict.jpg)

---

## Getting a free API key

**OpenRouter (runs the council, free):**

1. Create an account at [openrouter.ai](https://openrouter.ai).
2. Open [openrouter.ai/keys](https://openrouter.ai/keys) and click **Create Key**.
3. Paste it into the page (**API keys**, top right), or set it before starting:

   ```bash
   export OPENROUTER_API_KEY=<paste your key here>
   ```

**Gemini (optional, adds web research):** create a key at
[aistudio.google.com/apikey](https://aistudio.google.com/apikey) and paste it the same
way, or set `GEMINI_API_KEY`.

| Provider | Free limits (at the time of writing) | What that means |
|---|---|---|
| OpenRouter `:free` models | 20 requests a minute, 50 a day | about 3 full council sessions a day |
| Gemini free tier | about 5 requests a minute, 20 a day per model | web research for each session |

A session with one debate round uses up to 14 requests (framing, four opening statements,
four cross-examinations, up to four revisions, and the Judge). The page tells you how many
free requests you have left and refuses to start a session that would not fit, rather than
failing halfway. Calls are paced automatically to stay within per-minute limits.

**Your keys stay on your computer.** Keys pasted into the page are held only in the local
server's memory until you stop it: never written to disk, never logged, never sent back to
the browser. The server listens only on `127.0.0.1`, so other machines cannot reach it.

The default model is `nvidia/nemotron-3.5-super-vl:free`; `ai-council models` lists the
free models your key can use and how well each supports structured output.

---

## Using it

### In the browser (default)

```bash
uvx --from git+https://github.com/Riti16/aicouncil ai-council
```

Type a question, optionally add background (budget, market, constraints), choose the
number of debate rounds, and click **Convene the council**. You will see the framing,
each member's opening position, the cross-examination as it happens, how each stance
moved, and the Judge's verdict. Every session is saved and can be replayed later from the
same page. The **Evaluation** tab shows benchmark results.

### In the terminal

```bash
uvx --from git+https://github.com/Riti16/aicouncil ai-council ask "Should we rewrite our monolith as microservices?"
```

Tip: to type a shorter command, install it once with
`uv tool install git+https://github.com/Riti16/aicouncil`, then just run `ai-council`.

| Command | What it does |
|---|---|
| `ai-council` | Open the web interface (`--port`, `--no-browser`) |
| `ai-council ask "question"` | Run one session in the terminal and print the report |
| `ai-council ask "question" --context-file notes.md` | Give the council background information |
| `ai-council ask "question" --rounds 0` | Skip the debate: opening statements and the Judge only (6 requests) |
| `ai-council ask "question" --judge-model <model>` | Use a different model for the Judge |
| `ai-council models` | List the models your key can use |
| `ai-council eval ...` | Run the evaluation ([below](#does-the-council-actually-decide-better)) |

### From Python

```python
from ai_council import run_council

result = run_council(
    "Should our coffee shop open a second location?",
    context="Profit is $60k a year and the owner works in the shop 50 hours a week.",
)
print(result.verdict.label, "-", result.verdict.recommendation)
for challenge in result.challenges:
    print(challenge.id, challenge.challenger, "->", challenge.target_claim_id, challenge.argument)
```

---

## Does the council actually decide better?

This is the question the project exists to answer, so it comes with an evaluation harness.
Four systems answer the same decisions with the same model:

| System | What it is | Why it is included |
|---|---|---|
| **Single call** | One model, one answer | The normal "just ask the AI" baseline |
| **Single call, deliberate** | One call at higher effort, told to argue four perspectives itself | Separates "more thinking" from "more agents" |
| **Council, no debate** | Opening statements and the Judge only (in the benchmark it reuses the full council's opening statements, so it costs one extra call) | Measures what the separate perspectives add |
| **Council with debate** | The full process | Measures what the debate adds on top |

A separate model, ideally from a different family, grades every answer **blind** against
a checklist written in advance for each scenario: which risks and considerations it
covered, whether it caught a planted flaw (12 built-in scenarios, 4 of them with traps
such as a misleading survey statistic or a false premise), reasoning quality and
usefulness. The report pairs results by scenario, gives 95% confidence intervals, and
counts cost and time. Before trusting the model grader, you can export a blinded sheet for a
person to score and measure how well the two agree.

![Evaluation dashboard](docs/images/evaluation.jpg)

**Pilot result** (1 scenario, bundled as a sample, free models):

| | Single call | Deliberate | Council, no debate | Council with debate |
|---|---|---|---|---|
| Risks covered (0–1) | 0.92 | 0.67 | 0.92 | **1.00** |
| Caught the planted flaw | yes | yes | yes | yes |
| Reasoning / usefulness (1–5) | 4 / 5 | 3 / 3 | 4 / 4 | 4 / 5 |
| Model calls · tokens · seconds | 1 · 4k · 36 | 1 · 2k · 23 | 6 · 30k · 131 | 14 · 110k · 261 |

The council covered the most and won a blind head-to-head against the single call, at
about 27 times the tokens. **One scenario proves nothing**: the full benchmark is needed
before drawing conclusions (see [limitations](#limitations-and-roadmap)).

Run it yourself (every command can be rerun; finished work is skipped, and when a daily
free quota runs out the run pauses and continues the next day):

```bash
ai-council eval scenarios                                  # list the 12 scenarios
ai-council eval plan  --name mine                          # how many requests it needs
ai-council eval run   --name mine --scenarios s04-germany-survey,s06-supplier-prepay
ai-council eval grade --name mine --grader-provider openrouter --grader-model baidu/ernie-5.5-flash-preview:free --pairwise council,single
ai-council eval report --name mine                         # also shown in the Evaluation tab
ai-council eval review-export --name mine                  # blinded sheet for a person to score
```

---

## How it is built

**[LangGraph](https://github.com/langchain-ai/langgraph)** runs the meeting. Think of it
as a flowchart engine:

- **State** is the shared notebook of a session: the framing, evidence, every position in
  every round, every challenge and reply, and the verdict. Lists are *appended to*, never
  overwritten, so the full history is kept.
- **Nodes** are the steps (`frame_problem`, `research`, `check_data`, `opening_statement`,
  `simulate`, `cross_examine`, `respond_and_revise`, `judge`). Each is a plain Python
  function that returns what to add to the notebook. `check_data` and `simulate` are the
  statistical tools: code only, no model calls.
- **`Send`** runs the four members in parallel, giving each only the information it is
  allowed to see at that step.
- **Join nodes** wait for all four before moving on; a **conditional edge** decides
  whether to debate or go to the Judge (the app allows one round; the graph itself can do
  more, stopping early once positions settle).

Every model call fills in a fixed form (a Pydantic schema), so answers are structured data
rather than free text. The code then adds IDs, checks references and enforces the debate
rules. Agents talk to models through one small interface, so OpenRouter, Gemini, Claude,
or a scripted fake used in tests are interchangeable.

```
src/ai_council/
  agents/specs.py      the four roles, as data (adding a role = adding one entry)
  agents/roles.py      Framer, Researcher, CouncilMember, Judge
  prompts.py           every instruction the models receive
  schemas.py           the forms: claims, challenges, responses, verdict, numbers
  tools/               the statistical tools: safe formulas, data checks, simulation, sensitivity
  state.py, graph.py   the LangGraph state and flowchart
  council.py           run_council(): runs a session, returns the full record
  llm/                 OpenRouter, Gemini and Claude clients, rate limiting, retries
  eval/                benchmark scenarios, the four systems, grading, reports
  web/                 FastAPI server, live event stream, the page, bundled samples
  cli.py               the ai-council command
tests/                 129 tests; they run offline with a scripted model, no keys needed
docs/ARCHITECTURE.md   the detailed design
```

---

## Configuration

| Setting | What it does |
|---|---|
| `OPENROUTER_API_KEY` | Runs the council on OpenRouter's free models (or paste it into the page) |
| `GEMINI_API_KEY` | Adds web research through Google Search (or paste it into the page) |
| `ANTHROPIC_API_KEY` | Runs the council on Claude instead (paid) |
| `AI_COUNCIL_HOME` | Where sessions and evaluations are saved (default `~/.ai-council`) |

If several keys are set, the council runs on OpenRouter, then Gemini, then Claude; use
`ai-council ask --provider ...` to choose.

---

## Development

```bash
git clone https://github.com/Riti16/aicouncil
cd aicouncil
uv run --extra dev pytest        # creates .venv, installs the project, runs the 99 tests
uv run ai-council                # run your working copy
```

Adding a council member means adding one `AgentSpec` in
[`agents/specs.py`](src/ai_council/agents/specs.py): a name, a claim prefix, an
objective, what it looks for, its discipline, and its duty in cross-examination. The graph
fans out to however many members it is given.

---

## Limitations and roadmap

Honest notes on where things stand:

- **Free models are weaker** than paid frontier models. They sometimes write more claims
  than asked (the code keeps the first six) or wrap JSON in prose (the code repairs it or
  asks again).
- **Members concede too easily.** In the recorded sessions every challenge was conceded or
  partly conceded; none was rebutted. The concessions looked justified, but a debate where
  nobody ever holds their ground is weaker than it should be. This is the top item to
  measure and tune.
- **The evaluation has only been piloted** on one scenario, and the scenario checklists
  were drafted, not yet reviewed by a person.
- **Web research depends on the Gemini free tier**, which allows few requests a day; when
  it is used up, sessions continue without evidence.
- **One live session at a time**, to protect small free quotas.
- **The simulation is only as good as its inputs.** The inputs are drawn independently (a
  real model might link, say, price and sign-ups), and the formula is written by a model,
  so it can leave something out. The code checks that the formula is safe arithmetic, not
  that it is the right model of the business.

Next: run the full 12-scenario benchmark, add human review of the checklists, tune the
debate so members defend well-supported claims, and tune the "deliberate" baseline.

---

## License

[MIT](LICENSE): free to use, modify and share, with attribution.
