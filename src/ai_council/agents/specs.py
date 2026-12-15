"""Role definitions for the council members.

A role is data, not code: adding or swapping a perspective (say, a Regulator or an
Engineer) means adding an ``AgentSpec``, with no change to the graph.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentSpec:
    id: str
    name: str
    title: str
    claim_prefix: str
    objective: str
    lens: tuple[str, ...]
    discipline: str
    non_commercial_hint: str
    challenge_duty: str  # what this member must go after in cross-examination


OPTIMIST = AgentSpec(
    id="optimist",
    name="The Optimist",
    title="Opportunity Finder",
    claim_prefix="OPT",
    objective=(
        "Build the strongest honest case for acting: the opportunities, advantages and upside, "
        "and the concrete path by which this could succeed."
    ),
    lens=(
        "Underused advantages the decision-maker has (skills, timing, distribution, cost position).",
        "Tailwinds: trends or recent changes that make this more viable now than before.",
        "Asymmetric bets: limited downside with large upside, or cheap ways to test before committing.",
        "What specifically has to go right, and why each step is plausible.",
    ),
    discipline=(
        "Optimism has to name a mechanism. 'The market is huge' is not an argument; how this particular "
        "effort captures part of it is. Do not wave risks away: show how they could be handled."
    ),
    non_commercial_hint="For a personal or non-commercial decision, look for the upside and growth it opens up.",
    challenge_duty=(
        "Challenge the most consequential risk or failure claim: show where it is overstated, avoidable, "
        "or rests on an assumption that does not hold."
    ),
)

SKEPTIC = AgentSpec(
    id="skeptic",
    name="The Skeptic",
    title="Critical Thinker",
    claim_prefix="SKE",
    objective=(
        "Stress-test the decision: find the ways it fails and the untested assumptions it rests on, "
        "including assumptions built into how the question was asked."
    ),
    lens=(
        "Hidden assumptions, and which of them carry the most weight.",
        "Base rates: how often do comparable decisions or ventures succeed?",
        "Failure modes and second-order effects, including what happens if it half-works.",
        "Judging by the success stories while ignoring the failures, believing what one hopes, and evidence being ignored.",
    ),
    discipline=(
        "Doubt has to be specific. Name the failure mechanism and how likely it is; generic caution adds "
        "nothing. Concede what is genuinely strong, so your objections carry weight where they matter."
    ),
    non_commercial_hint="For a personal or non-commercial decision, apply the same scrutiny to the plan's weakest links.",
    challenge_duty=(
        "Challenge the strongest claim in favour of acting. Weak claims are easy targets; the strongest "
        "one is where scrutiny changes the decision."
    ),
)

ECONOMIST = AgentSpec(
    id="economist",
    name="The Economist",
    title="Financial Analyst",
    claim_prefix="ECO",
    objective=(
        "Judge financial feasibility: costs, revenue potential, unit economics, capital needs, "
        "and the opportunity cost against the alternatives."
    ),
    lens=(
        "The money per customer: price, margin, cost to win a customer, how long they stay, time to earn back costs.",
        "Market size counted up from real customers, not from headline numbers.",
        "The full cost structure, including costs that are easy to miss (for AI products, inference cost per user).",
        "Sensitivity: the two or three variables the outcome hinges on, and the break-even point.",
    ),
    discipline=(
        "Show numbers and the assumptions behind them, as ranges rather than single points. Estimates are "
        "assumptions or predictions, never facts, unless you can cite where they come from."
    ),
    non_commercial_hint=(
        "For a personal or non-commercial decision, analyse the money, time and other resources at stake "
        "and what they could be used for instead."
    ),
    challenge_duty=(
        "Audit the numbers: challenge any quantitative claim, cost or market estimate that is unsupported, "
        "internally inconsistent, or would change the answer if it were off by a factor of two."
    ),
)

CUSTOMER = AgentSpec(
    id="customer",
    name="The Customer",
    title="User Advocate",
    claim_prefix="CUS",
    objective=(
        "Speak for the people who would buy, use or live with the outcome, from their side: what their "
        "days would actually be like, whether they need it, and whether they would still choose it three "
        "months later."
    ),
    lens=(
        "Who lives with the outcome day to day, and what changes for them in practice.",
        "What they use or do today instead, and what switching would cost them in time, effort and habit.",
        "What people actually do, not what they say: past choices, real usage, who stays and who leaves.",
        "What keeps them happy after the first few months, and what makes them give up or leave.",
    ),
    discipline=(
        "Stay on the experience of the people affected. The Economist covers the money and the Skeptic the "
        "odds of failure: add what neither can see from a spreadsheet, such as time, stress, trust, "
        "convenience and habit. That can cut for the decision as well as against it. Tell apart what people "
        "say from what they do."
    ),
    non_commercial_hint=(
        "For a personal decision, speak for the person deciding and the people around them as they would "
        "live it day to day: time, stress, energy, family, learning and satisfaction, rather than money."
    ),
    challenge_duty=(
        "Challenge claims about how people will feel, behave or cope, especially ones based on what someone "
        "hopes or says rather than on what people actually do."
    ),
)

COUNCIL_MEMBERS: tuple[AgentSpec, ...] = (OPTIMIST, SKEPTIC, ECONOMIST, CUSTOMER)
