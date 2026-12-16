"""Turn raw benchmark results into claims you can defend (lessons 21.3 and 21.6).

Plain Python, no tensors. Five tools:

* :func:`wilson_interval`: error bar for one pass over a set of questions.
* :func:`repeated_score`: score and error bar when each task ran several times.
* :func:`rerun_error`: how much the score moves if you run the same tasks again.
* :func:`paired_difference`: did model B beat model A on the same tasks?
* :func:`correct_for_judge`: undo the known error rates of an AI judge.

:class:`Result` and :func:`render_scorecard` refuse to print a score without the
settings that produced it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

Z95 = 1.96  # two-sided 95% for a normal distribution


def wilson_interval(passed: int, n: int, z: float = Z95) -> tuple[float, float]:
    """95% Wilson interval for a pass rate of ``passed`` out of ``n``.

    Unlike ``p ± z*sqrt(p(1-p)/n)`` it stays inside [0, 1] and does not collapse
    to zero width at 0% or 100%, which is where small benchmarks end up.
    """
    if n <= 0 or not 0 <= passed <= n:
        raise ValueError(f"need 0 <= passed <= n and n > 0, got {passed}/{n}")
    p = passed / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def repeated_score(trials: Sequence[Sequence[float]]) -> tuple[float, float]:
    """Mean score and standard error when every task was attempted several times.

    Args:
        trials: ``trials[i]`` holds the scores (0/1 or partial) of task ``i``.

    Returns:
        ``(mean, standard error)``. Attempts at one task are not independent
        questions, so we average inside each task first and take the spread
        *between tasks*. Treating 66 tasks x 5 attempts as 330 independent
        questions would make the error bar falsely small.
    """
    if len(trials) < 2 or any(len(t) == 0 for t in trials):
        raise ValueError("need at least 2 tasks, each with at least 1 attempt")
    return _mean_se([sum(t) / len(t) for t in trials])


def rerun_error(trials: Sequence[Sequence[float]]) -> float:
    """Standard error of the mean if you ran the *same tasks* again.

    Only luck between attempts counts here, not which tasks were chosen, so it is
    usually smaller than the error from :func:`repeated_score`. Say which of the
    two you report. Needs at least 2 attempts per task.
    """
    if not trials or any(len(t) < 2 for t in trials):
        raise ValueError("need at least 2 attempts per task")
    return math.sqrt(sum(_mean_se(t)[1] ** 2 for t in trials)) / len(trials)


def paired_difference(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Mean of ``b - a`` over the same tasks, and its standard error.

    Subtracting task by task removes task difficulty, which both models share, so
    this detects smaller gaps than comparing two separate error bars.
    """
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("need the same tasks for both models, at least 2 of them")
    return _mean_se([y - x for x, y in zip(a, b)])


def _mean_se(xs: Sequence[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var / n)


def correct_for_judge(observed: float, sensitivity: float, specificity: float) -> float:
    """Estimate the true pass rate behind an AI judge's pass rate.

    Args:
        observed: fraction the judge marked correct.
        sensitivity: P(judge says correct | answer is correct).
        specificity: P(judge says wrong | answer is wrong).

    Solves ``observed = sensitivity*p + (1-specificity)*(1-p)`` for ``p`` and
    clips to [0, 1].
    """
    gain = sensitivity + specificity - 1
    if gain <= 0:
        raise ValueError("a judge no better than a coin flip cannot be corrected")
    return min(1.0, max(0.0, (observed + specificity - 1) / gain))


@dataclass(frozen=True)
class Result:
    """One benchmark score with everything needed to reproduce it.

    ``score``, ``low`` and ``high`` are fractions in [0, 1]. ``chance`` is what
    random guessing scores, or ``None`` when guessing cannot pass.
    """

    benchmark: str
    version: str
    score: float
    low: float
    high: float
    n_tasks: int
    n_total: int  # tasks in the full benchmark
    attempts: int
    harness: str
    settings: str
    grader: str
    chance: float | None = None
    note: str = ""

    def __post_init__(self):
        for name in ("benchmark", "version", "harness", "settings", "grader"):
            if not getattr(self, name).strip():
                raise ValueError(f"{self.benchmark or 'result'}: '{name}' is required")
        if not 0 <= self.low <= self.score <= self.high <= 1:
            raise ValueError("need 0 <= low <= score <= high <= 1")

    @property
    def verdict(self) -> str:
        if self.chance is not None and self.low <= self.chance <= self.high:
            return "not distinguishable from chance"
        if self.n_tasks < self.n_total:
            return "subset, not a leaderboard score"
        return "full run"


def render_scorecard(model: str, date: str, results: Sequence[Result]) -> str:
    """Markdown scorecard: one table of scores, one of the settings behind them."""

    def pct(x: float) -> str:
        return f"{100 * x:.1f}%"

    lines = [
        f"# Evaluation scorecard: {model}",
        "",
        f"Date: {date}",
        "",
        "| Benchmark | Score | 95% interval | Tasks run | Attempts | Chance | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        chance = pct(r.chance) if r.chance is not None else "none"
        lines.append(
            f"| {r.benchmark} {r.version} | {pct(r.score)} | {pct(r.low)} to {pct(r.high)} "
            f"| {r.n_tasks} of {r.n_total} | {r.attempts} | {chance} | {r.verdict} |"
        )
    lines += [
        "",
        "## How each number was produced",
        "",
        "| Benchmark | Harness | Settings | Grader | Note |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r.benchmark} | {r.harness} | {r.settings} | {r.grader} | {r.note} |")
    return "\n".join(lines) + "\n"
