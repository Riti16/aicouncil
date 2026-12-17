# AI Council: Architecture

AI Council puts a decision in front of specialised agents who argue it from opposed
perspectives, and an independent Judge who rules on the merits. The project has to show
two things: that the debate is real (agents attack specific claims and change their
minds for stated reasons) and that the council produces measurably better decisions
than a single model, at a cost we can quantify.

Status: **Phases 1–4 implemented**: framing, web research, independent opening
statements, cross-examination and revision rounds, the Judge, the evaluation harness,
and the web interface. Everything runs on free model tiers.

---

## 1. Execution flow

```
START
  │
  ▼
frame_problem ─────────── Framer: neutral restatement, options, hidden assumptions, gaps
  │
  ▼
research ──────────────── web search → shared evidence ledger (E-1, E-2, …)
  │
  ▼
check_data ────────────── code: checks the decision model; data checks → computed facts (N-1, …)
  │
  ├─ Send ─► opening_statement × N      parallel, isolated: each member sees only the
  │                                      question, frame and ledger
  ▼
close_round ◄──────────────────────────────────────────────┐   (join)
  │                                                         │
simulate ──────────────── code: Monte Carlo + sensitivity from the members' estimates,
  │                       rerun only if an estimate changed → computed facts
  │                                                         │
  ├─ debate still moving and round < max_rounds?            │
  │     │ yes                                               │
  │     ├─ Send ─► cross_examine × N    each member sees the others' current positions
  │     ▼                               and issues 1–3 challenges at specific claim ids
  │   exchange_challenges (join)                            │
  │     ├─ Send ─► respond_and_revise × N   each member sees only the challenges aimed at
  │     │                                   it; concedes or rebuts, then revises ───────┘
  │ no
  ▼
judge ─────────────────── Verdict
  │
  ▼
END
```

A default run has one debate round: 1 framing + N opening + N cross-examination + up to
N revision calls + 1 Judge, so at most 14 model requests with four members (research is one
more call, to Gemini, when a Gemini key is set). With no debate it is 6. The app caps debates
at one round (`MAX_DEBATE_ROUNDS`); library callers can pass a larger
`CouncilConfig.max_rounds`, and later rounds then run only while something is still moving.

**One change from the original sketch:** the Customer runs in parallel with the other
three rather than after them. In the opening round every member should commit to a
position before seeing anyone else's, otherwise later speakers anchor on earlier ones
and the council loses the independent signal it exists to produce. Interaction happens
in the debate rounds, where it is structured and traceable.

**Why a framing step.** Four agents given a raw question will each answer a slightly
different question. The Framer produces one shared `ProblemFrame` (decision statement,
options including doing nothing, embedded assumptions, information gaps, success
criteria) so they disagree about the answer, not the question. It is told not to take a
position.

**Statistical tools (code, not model calls).** The Framer also writes a `DecisionModel`
(an outcome, a formula over two to six named inputs with neutral low / likely / high
ranges, and a break-even threshold) and copies any sample-based `DataPoint`s the user gave.
Members add their own `estimates` for the inputs in their opening statements and may send
`revised_estimates` when they revise. `ai_council.tools` does the rest without any model:

- `formula.py` parses the formula with `ast` and accepts only arithmetic on declared names
  (+ - * / **, numbers, min, max, abs); constants become floats so `**` cannot build huge
  integers; failed arithmetic (x/0, overflow) becomes NaN and is left out.
- `data_checks.py`: Wilson 95% interval and sample size for ±5 points for a single rate;
  two-proportion z-test, 95% interval for the difference and the sample per group for 80%
  power for an A/B test.
- `simulation.py`: PERT draws (a smooth curve peaked at the likely value, bounded by the
  range), 10,000 scenarios per member with a fixed seed shared by all members (so their
  differences come from their numbers, not the draws), the pooled distribution, a
  histogram, and a tornado sensitivity analysis with break-even values found by bisection.

The outcome must be one where more is better (profit, savings): a scenario counts as paying
off when the outcome reaches the threshold. The Framer is told to turn a cost into a saving,
and `check_model` refuses an outcome that still reads as a cost (`less_is_better`), with the
reason in the note, rather than report the chance backwards.

Results are stored in `numbers: NumbersReport` and appended to `facts` as `Evidence` with
`computed=True` and ids `N-1`, `N-2`, … Members and the Judge see the evidence ledger as web
findings followed by computed facts. Questions without quantities skip the tools, with the
reason recorded in `NumbersReport.note`.

---

## 2. State schema

`src/ai_council/state.py`

| Field | Type | Reducer | Written by |
|---|---|---|---|
| `question` | `str` | overwrite | input |
| `context` | `str \| None` | overwrite | input (optional background, e.g. budget, market notes) |
| `frame` | `ProblemFrame` | overwrite | `frame_problem` |
| `evidence` | `list[Evidence]` | overwrite | `research` |
| `research_note` | `str \| None` | overwrite | `research` (why the ledger is empty, if it is) |
| `assessments` | `list[AgentAssessment]` | **append** | `opening_statement` (round 0), `respond_and_revise` (round 1..n) |
| `challenges` | `list[Challenge]` | **append** | `cross_examine` |
| `responses` | `list[ChallengeResponse]` | **append** | `respond_and_revise` |
| `round` | `int` | overwrite | `close_round` (last completed round) |
| `verdict` | `Verdict` | overwrite | `judge` |
| `calls` | `list[LLMCall]` | **append** | every node (tokens, latency, cost, request id) |

Two decisions matter here:

- **History is append-only.** `assessments` keeps every position from every round, tagged
  with `round`, instead of overwriting. Position tracking in the UI, "who changed their
  mind and why", and debate metrics all read from this list.
- **Parallel branches get a payload, not the state.** `MemberTask` carries only what the
  protocol lets a member see at that step. In the opening round a member cannot read
  another member's statement because it is never handed one; when revising, it is
  handed only the challenges aimed at it.

### Data contracts

`src/ai_council/schemas.py` separates what the model fills in (`*Output`) from what the
graph stores (records with identity added in code).

**`ClaimOutput` → `Claim`**: the unit of argument.

| Field | Purpose |
|---|---|
| `statement` | one specific, checkable claim |
| `claim_type` | `fact` / `assumption` / `prediction` / `opinion` |
| `basis` | reasoning or evidence |
| `evidence_ids` | ledger items that support it; unknown ids are stripped in code |
| `source` | other citation: `"user context"` (only for what the user supplied), a named report, or `null` (= model memory) |
| `confidence` | 0–1 |
| `id` | assigned in code: `OPT-1`, `SKE-3`, … so debate and Judge can reference claims exactly |
| `introduced_round`, `amended_round` | when the claim appeared and when it was last restated |

**`AgentAssessment`** (one per member per round): `thesis`, `stance`
(`support … oppose`), `confidence`, `claims`, `risks`, `conditions`,
`would_change_my_mind`, `open_questions`, `recommendation`.
`would_change_my_mind` makes each position falsifiable and gives challengers a target.
After a debate round it also carries `revision_note`, `persuaded_by` (challenge ids),
`withdrawn_claim_ids` (cumulative) and `unexplained_shift`.

**`Evidence`**: `id` (`E-n`), `statement`, `sources` (title, url).

**`Challenge`**: `id` (`CH1-SKE-2`), `round`, `challenger`, `target_claim_id`,
`target_agent`, `kind` (counter_evidence / flawed_reasoning / unsupported_assumption /
mislabelled_claim / missing_consideration), `severity`, `argument`, `evidence_ids`.

**`ChallengeResponse`**: `challenge_id`, `responder`, `response` (concede /
partially_concede / rebut), `reasoning`, `error_shown` (for a concession: the fact, number or
step the challenge proved wrong; empty for a rebuttal).

**`Verdict`**: `label` (`go` / `conditional_go` / `no_go` /
`insufficient_information`), `recommendation`, `rationale`, `confidence`,
`debate_summary`, `argument_evaluations` (one per member: strength, best point, weakest point),
`claim_rulings` (decisive / accepted / discounted / rejected, with reasons), `key_risks`
with mitigations, `trade_offs`, `unresolved_disagreements`, `uncertainties`,
`verdict_would_change_if`, `next_steps`.

**`LLMCall`**: node, agent, model actually served, tokens, latency, estimated cost.

---

## 3. Agent interfaces

`src/ai_council/agents/`

```python
@dataclass(frozen=True)
class AgentSpec:            # a role is data, not code
    id: str; name: str; title: str; claim_prefix: str
    objective: str; lens: tuple[str, ...]; discipline: str; non_commercial_hint: str

    challenge_duty: str     # what this member must go after in cross-examination

class Framer:
    def frame(question, context) -> (ProblemFrame, LLMCall)

class Researcher:           # best effort: failures leave an empty ledger, with a note
    def research(question, context, frame) -> (list[Evidence], LLMCall | None, note | None)

class CouncilMember:
    def opening_statement(question, context, frame, evidence) -> (AgentAssessment, LLMCall)
    def cross_examine(..., own, others, names) -> (list[Challenge], LLMCall)
    def respond_and_revise(..., own, challenges, names)
        -> (AgentAssessment, list[ChallengeResponse], LLMCall | None)   # no call if unchallenged

class Judge:
    def rule(question, context, frame, evidence, assessments, challenges, responses, note) -> (Verdict, LLMCall)

class LLMClient(Protocol):  # agents never import a vendor SDK
    def generate(*, system, prompt, schema, effort, node, agent_id=None) -> LLMResult[T]

class SupportsResearch(Protocol):  # optional; GeminiLLM implements it with Google Search grounding
    def research(*, system, prompt, effort, node) -> ResearchResult
```

- **Adding a perspective** (Regulator, Engineer, Competitor) is one `AgentSpec` passed in
  `members=`; the graph fans out to however many members it is given. Tests cover a
  five-member roster.
- **Providers** live in `llm/`: `OpenRouterLLM`, `GeminiLLM` and `AnthropicLLM`.
  `create_llm()` picks the first with a key set (OpenRouter, Gemini, Claude). The
  research and Judge steps can each use their own client (`research_llm`, `judge_llm`),
  e.g. members on a free OpenRouter model, research on Gemini's Google Search.
- **Each member can have its own model** (`member_llms`, a member id → client map). The web
  server fills it from `MIXED_MEMBER_MODELS` in `config.py`, a list of free models per member.
  The first one on OpenRouter's free list that day, up right now, and not taken, is the
  member's own: no two members (nor a member and the Judge) share one. "Up" comes from
  OpenRouter's public endpoint status (`/models/{id}/endpoints`, no key, no quota): a model is
  skipped only if every provider serving it had 0% uptime in the last 5 minutes, or reports
  no recent uptime and a negative status (`OpenRouterLLM.check_up`). A negative status with
  recent uptime above 0 has been seen on a model that was answering, so uptime wins. The rest of its list, minus other members'
  own models, become its fallbacks, wrapped in a `FallbackLLM`: when a model fails (2
  attempts each), the next takes over for the rest of the session. Free models are often
  rate-limited by their provider, so the lists put models from other providers first. Slow
  models (several minutes a reply) are left out. After the list, the member falls back to the
  main chain: the main model, then `MAIN_BACKUP_MODELS` (`main_chain` in the server), which
  also frames the question, rules as the Judge and answers as the single AI. If that fails
  too, the member misses the step:
  an `Absence` is recorded, shown on the page and passed to the Judge. Each member's own model
  is saved as `CouncilResult.planned_models`, so the page can show a switch, live or in a
  replay. A daily-quota error stops at once: every model on the key shares it. The CLI runs
  every member on one model.
- **`OpenRouterLLM`** calls OpenRouter's chat-completions API over plain HTTP. It reads
  each model's supported parameters from the public model list and picks the strongest
  JSON mode available: strict JSON schema (with `provider.require_parameters`), else JSON
  mode plus the schema in the prompt, else the schema in the prompt alone. It sends
  `reasoning.effort` only to models that support it. A reply that fails validation gets
  one repair attempt with the error quoted back; `extract_json` also finds the JSON inside
  a model's `<think>` block or surrounding chatter. Only `:free` models are allowed when the
  main model is free: `with_model` refuses anything else. Free models are paced to 20
  requests a minute; a daily-quota 429 fails at once with `quota_exhausted` and a message
  saying when the quota resets (midnight UTC). The CLI and the web server check the key's
  remaining free requests before starting and refuse a session that would not fit. No
  identifying headers are sent. When OpenRouter only says "Provider returned error", the
  provider's own reason (from the error's metadata) is added to the message. Strict schemas
  get `additionalProperties: false` on every object (`strict_schema`); some providers refuse
  them otherwise. Output is capped at 32,000 tokens (or the model's limit). A request is given
  up after `REQUEST_DEADLINE_S` (6 minutes) in all: OpenRouter keeps a slow request open with
  blank padding, so a silence timeout alone would wait forever.
- **`retry_when_busy`** (in `llm/base.py`) wraps the steps that cannot be skipped: framing,
  the Judge, and every grading step. If every model in the chain has failed, it waits
  `BUSY_PAUSE_S` (60 s), restarts the chain at its first model and tries again, 3 times in
  all. A used-up daily quota stops at once.
- **`GeminiLLM`** calls Gemini (`gemini-4-hydrogen` by default) through
  `models.generate_content` with the Pydantic schema sent as `response_json_schema`
  (refs inlined) and the reply validated against the same model. Council effort maps to
  `thinking_level`; a model that rejects thinking settings is retried without them.
  Rate-limit and server errors are retried with backoff. Safety blocks, truncation,
  invalid JSON and API errors raise `CouncilLLMError`.
- **`AnthropicLLM`** calls Claude (`claude-opus-5-5` by default) through
  `beta.messages.parse` with the Pydantic schema as the structured-output format,
  per-role `effort` (framing `low`, members `medium`, Judge `high`), and server-side
  refusal fallbacks so a safety decline on one call does not sink the run. Refusals,
  truncation and unparsable output raise `CouncilLLMError`.
- **`ClaudeCodeLLM`** (`--provider claude-code`) runs each call as one `claude -p` turn
  with your own Claude subscription (`claude auth login` once), so there is no API key or
  API billing. `claude-sonnet-5-5` is the default. The CLI's `sonnet` alias can still point
  to an older model, so the model is named explicitly.
  - **Isolation:** tools, setting files, MCP servers and slash commands are off. The run
    starts in an empty folder, and variables from a parent Claude Code session or an API
    key are removed. The role's prompt is the whole system prompt.
  - **Output:** the reply must match the role's schema (`--json-schema`). Claude sometimes
    submits an empty object until Claude Code gives up. When that happens, the call is
    asked once more for plain JSON, which is checked in code.
  - **Errors:** a full plan limit or a signed-out CLI stops the run at once.
- **Tests** substitute a scripted `LLMClient`, so the graph runs offline and
  deterministically.

### How the design enforces the four capabilities

| Capability | Mechanism |
|---|---|
| **A. Agents disagree** | Opposed objectives per role; prompts say a member's value is what *others* will miss, not balance; independent opening statements; every challenge must target another member's claim id (own, withdrawn or unknown targets are dropped in code); role-specific challenge duties |
| **B. Evidence-backed** | Every claim typed fact/assumption/prediction/opinion; a shared evidence ledger from live web search; claims and challenges cite ledger ids, and ids that do not exist are stripped; the Judge is told unsourced facts come from memory |
| **C. Minds can change** | Every challenge gets concede / partially concede / rebut with reasons; claims are withdrawn, amended (same id) or added; a stance change must cite a challenge the member actually received, otherwise it is flagged `unexplained_shift` for the Judge |
| **D. No majority vote** | Judge told members are advocates, not independent votes; rules per claim and per argument; sees withdrawn claims, unanswered challenges and position history; no vote tally is computed or shown |

---

## 4. The debate protocol

The failure mode of multi-agent debate is five paragraphs that politely "build on" each
other. The protocol prevents that by making every interaction **target a claim id** and
every revision **cite the challenge that caused it**. All ids are assigned and checked
in code, so the model cannot invent a target, a citation or a claim.

**`research`** (once, before opening statements). One Gemini call with Google Search
grounding answers the frame's key questions; each grounded sentence becomes a ledger
item with the pages that support it. It is a separate call because structured output and
search do not combine reliably in one request, and a shared ledger stops members arguing
past each other with different "facts". If the provider cannot search, or the search
fails or hits a quota, the council proceeds with an empty ledger and the Judge is told why.

**`cross_examine`** (parallel). Each member sees the other members' current positions and
issues 1–3 challenges. Role duties keep the pressure where it matters: the Skeptic goes
after the strongest claim for acting, the Economist audits numbers, the Customer audits
demand and willingness-to-pay claims, the Optimist goes after the most consequential
risk claim. Challenges aimed at the member's own claims, withdrawn claims or ids that
don't exist are dropped.

**`respond_and_revise`** (parallel). Each member sees only the challenges aimed at it,
answers each one (concede / partially concede / rebut, with reasoning), then withdraws,
amends (keeping the id) or adds claims and restates its position. New claims never reuse
a retired id. A stance change must list, in `persuaded_by`, a challenge the member
received; otherwise the position is flagged `unexplained_shift`, which the Judge sees.
A member nobody challenged keeps its position without a model call.

A concession has to name the error it gives way to (`error_shown`): the fact, number or step
that the challenge proved wrong. Some challenges only raise another consideration, ask for more
data or call a claim incomplete. They prove nothing wrong, so they get a rebuttal, and the point
goes into the member's conditions if it matters. This was added after an all-Sonnet test: 21
challenges were all conceded, fully or in part, with none rebutted. The Judge's transcript marks
each concession with the error shown or "named no error".

**`close_round` → continue?** Another round runs only while `round < max_rounds` and the
last round changed something: a stance, or a withdrawn, amended or new claim.

**`judge`** sees the ledger, final positions, the claims withdrawn along the way, the
transcript of challenges and responses (including unanswered ones), and each member's
stance history. It also gets `<points_still_standing>`: every claim still in a member's
final position that was not fully conceded. It must rule on each one, and carry each one it
accepts into the decision itself (a risk, trade-off, uncertainty, condition or next step).
In code, `keep_standing_points` adds any surviving point the Judge left unruled to the
verdict's uncertainties as "Not weighed in this verdict: …", without naming the member, so
blind grading stays blind. This was added because the Judge's summary had dropped points
that a single answer kept, such as a DPIA, sales tax and food labelling.

The run record adds `DebateStats` for Phase 3:
- challenges, unanswered challenges, withdrawals, stance changes and unexplained shifts;
- full and partial concessions, rebuttals, and concessions that named no error;
- points still standing, and how many of them the Judge left unruled.

---

## 5. Phase 3: evaluation (implemented in `src/ai_council/eval/`)

The question: **does the council make better decisions than a single model, and is the
improvement worth the cost?** Answering it honestly needs controls for the obvious
confound, which is that the council spends more compute.

**Arms** (same model, same output schema, so outputs are directly comparable):

1. **Single agent**: one call returns a `Verdict`.
2. **Single agent, compute-matched**: one model given a token budget comparable to the
   council's and asked to consider multiple perspectives. Separates "more thinking" from
   "multiple agents".
3. **Council, no debate**: Phase 1 output (an ablation isolating the debate's value).
4. **Council with debate**: Phase 2.

**Benchmark** (40–60 scenarios across business, product, career, policy and technical
decisions), each with a reference assessment written or reviewed by a person:
the considerations and risks a strong analysis must surface, known facts, and where one
exists, a defensible answer. It includes trap cases: a false premise in the question, a
misleading statistic in the context, and a "too good to be true" plan, to test whether
critical thinking actually happens. Scenarios with outcomes the model may have memorised
are kept to a labelled minority.

**Metrics**

| Metric | Measurement |
|---|---|
| Risk identification | recall of the reference checklist's risks and considerations |
| Factual accuracy | sample claims labelled `fact` and verify them; hallucination rate |
| Label honesty and calibration | share of `fact` claims that hold up; Brier score of claim confidence |
| Trap detection | did the output catch the planted flaw? |
| Decision quality | blind pairwise preference by human reviewers, plus a rubric-based LLM judge run in both orders |
| Consistency | k=5 runs per scenario: verdict-label agreement and verdict stability |
| Debate dynamics | challenges per claim, concession rate, stance changes with valid citations, rounds to convergence |
| Cost and latency | from `LLMCall` telemetry, per run |

The LLM judge is validated against the human labels on a subset (agreement reported)
before it is trusted on the rest. Results are paired by scenario, reported with
bootstrap confidence intervals, and broken down by category so the report shows where
the council helps, where it does not, and the cost per point of improvement.

### How it is built

| File | Role |
|---|---|
| `eval/scenarios.json`, `scenarios.py` | 12 starter scenarios (business, product, career, technical, policy, nonprofit), 4 with planted traps. Each has a `must_consider` checklist and `acceptable_labels`. All are drafts (`reviewed: false`) until a person checks them. |
| `eval/arms.py` | `single`, `deliberate` (one call, higher effort, told to argue four perspectives), `council_no_debate`, `council`. All return the same arm-neutral `Decision`. Research is off for every arm, since the single-call arms have no web access. |
| `eval/grading.py` | Blind model grader: per-item coverage, trap detection, reasoning quality and usefulness (1–5), plausibility of claims labelled fact. Coverage is graded on the decision only, not the members' claims, so the council is not rewarded for producing more text. The verdict label is checked against `acceptable_labels` in code. Optional head-to-head comparison asked in both orders; a winner must win both. |
| `eval/runner.py` | Resumable runs: every result is appended to JSONL as soon as it exists; reruns skip finished work; an exhausted quota pauses the run, and a budget check before each run stops a council run from being cut off halfway. |
| `eval/report.py` | Per-arm metrics (repeats averaged within a scenario first), paired differences from the baseline with bootstrap 95% CIs, risk recall by category, head-to-head tallies, failure rates, cost, latency and debate dynamics. Warns when references are unreviewed or there are fewer than 10 paired scenarios. |
| `eval/human.py` | Exports a blinded review sheet and CSV; imports the filled CSV, unblinds it, and reports human scores per arm and model–human agreement. |
| `eval/cli.py` | `ai-council eval scenarios / plan / run / grade / report / review-export / review-import`. |

**Free-tier budget.** When `council` and `council_no_debate` run together, the no-debate
verdict is a second Judge call on the council run's own opening statements
(`run_council_pair`): 1 extra call instead of a separate 6-call run, and a cleaner
comparison because both verdicts start from identical openings. Its record still lists the
shared calls, so its reported cost and time read as if it had run alone. One scenario
through all four arms therefore takes up to 17 calls (1 + 1 + 1 + 14), plus 1 grading call
per output and 2 per head-to-head comparison: about 23 per scenario, or roughly 6 days of
OpenRouter's 50 free daily requests for the full 12-scenario benchmark. Grading can run on
a different provider or model family so it does not compete with the arms for quota.

### Live grading (`eval/live.py`)

The web page can grade the question you just asked, with no scenario file. With **Grade
against a single AI** ticked, `LiveGrader` runs next to the council:

1. While the council works: the main model answers the question alone **3 times** in
   parallel (`SINGLE_TRIES`), and its most common verdict is the one graded
   (`pick_verdict`; if all three differ, the middle one on the GO … NO GO scale). Asking one
   model several times is a strong baseline, so the council is not compared with one
   unlucky answer.
2. Also during the run: a grader model (`GRADER_MODELS`, a different family from the main
   model where possible) writes a checklist from the question alone, before any answer exists.
   The grader is a `FallbackLLM` over every listed grader model that is up, so one busy model
   does not stop the grading, and each grading step uses `retry_when_busy`.
3. After the verdict, if there was a debate: the Judge rules a second time on the opening
   statements only (node `judge_before_debate`). This is the "did the debate help?" arm.
4. The grader marks every arm blind against the checklist, then compares council and single
   AI head to head, asked twice with the order swapped.

That is 10 extra requests (3 + 1 + 1 + 3 + 2), or 9 with no debate (`grading_calls`). The
result is saved next to the session (`sessions/graded/`) and replays with it.

**Token use.** Members reason at low effort by default (`CouncilConfig.member_effort`),
and cross-examiners see a slim view of the other positions (thesis, claims with their
basis, and what would change each member's mind). Together with the six-claim cap, the
positions in each cross-examination prompt are about half the size they were in the
recorded sample session.

---

## 6. Phase 4: interface (implemented in `src/ai_council/web/`)

A FastAPI server (`ai-council`, which opens the page in your browser) and a single page with no build step (plain HTML, CSS
and JavaScript in `web/static/`).

**One event stream drives the page.** `run_council(on_update=...)` already reports each
finished graph node; `web/events.py` turns those updates into small JSON events
(`frame`, `research`, `position`, `challenges`, `responses`, `round_closed`, `verdict`,
`done`, plus `log` lines for rate-limit waits) and the server sends them as server-sent
events. The same module re-enacts a saved run as the same events (`replay_events`), so
live sessions and replays share one code path in the browser, and replays cost no quota.

| Endpoint | Purpose |
|---|---|
| `POST /api/runs`, `GET /api/runs/{id}/events` | start a live session and stream it; one at a time, and refused up front if today's free quota cannot cover it |
| `GET /api/saved`, `GET /api/saved/{name}/events` | list and replay saved sessions (`~/.ai-council/sessions/` plus the bundled sample); files from earlier record versions are upgraded on load |
| `POST /api/keys`, `DELETE /api/keys/{provider}` | set or forget an API key pasted into the page; checked first, kept in memory only |
| `GET /api/evals`, `GET /api/evals/{name}` | benchmark summaries (the page shows live grading instead; use `ai-council eval report`) |
| `GET /api/status` | provider, model, free requests left, roster |

**The page.** The Council tab has a short intro, the API-key box (shown until a key is
set), and the question box: examples, optional background, the debate setting, toggles for
research, mixed models and grading, the models on the council, a request budget for the
session, and a replay picker. During a session: a progress bar that stays in view, the
Judge's verdict at the top (details folded), a one-line summary of where the members ended
up, four member cards (stance, confidence, a short thesis, what changed, claims folded
away), the debate with every challenge and reply, the stance chart, and the numbers panel.
Below that, "What it's good for" lists the kinds of questions the council suits, each with
an example that fills the form. The Evaluation tab shows the live grading for the current
session: the verdicts side by side, the scores, "did the debate help?", and how it was
graded. Light and dark themes, and the layout works down to phone width.

---

## 7. Code map

```
src/ai_council/
  schemas.py        data contracts (LLM outputs and stored records)
  tools/            statistical tools: formula.py, data_checks.py, simulation.py (no model calls)
  state.py          LangGraph state with append reducers; MemberTask payload
  graph.py          build_council_graph(): nodes and edges
  council.py        run_council() -> CouncilResult (full traceable record + metrics)
  llm/base.py       LLMClient protocol, errors, pricing
  llm/openrouter.py OpenRouterLLM (free models, plain HTTP)
  llm/gemini.py     GeminiLLM (google-genai)
  llm/claude.py     AnthropicLLM (anthropic)
  llm/claude_code.py ClaudeCodeLLM (your Claude subscription via the claude CLI)
  prompts.py        system prompts and renderers
  agents/specs.py   the four council roles as data (incl. challenge duties)
  agents/roles.py   Framer, Researcher, CouncilMember, Judge
  render.py, cli.py Markdown report and `ai-council` command
  eval/             Phase 3: scenarios, arms, grading, runner, report, human review (`ai-council eval`),
                    and live grading of a web session (live.py)
  web/              Phase 4: FastAPI server, event stream, replay, static page, bundled samples
tests/              offline tests with a scripted LLM
```
