"""Phase 3: does the council make better decisions than a single model, and at what cost?"""

from .arms import ARMS, ArmResult, Decision, make_arm
from .grading import Grade, PairwiseResult, compare, grade
from .report import render_markdown, summarize
from .runner import EvalStore, grade_outputs, plan_calls, run_eval
from .scenarios import Scenario, load_scenarios

__all__ = [
    "ARMS",
    "ArmResult",
    "Decision",
    "EvalStore",
    "Grade",
    "PairwiseResult",
    "Scenario",
    "compare",
    "grade",
    "grade_outputs",
    "load_scenarios",
    "make_arm",
    "plan_calls",
    "render_markdown",
    "run_eval",
    "summarize",
]
