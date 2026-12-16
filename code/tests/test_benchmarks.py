"""Module 21: the lm-eval adapter and the scorecard statistics."""

import math

import pytest
import torch

from llmre.evaluation.harness import sequence_loglikelihood
from llmre.evaluation.lm_eval_adapter import CourseLM, load_model, save_model
from llmre.evaluation.scorecard import (
    Result,
    correct_for_judge,
    paired_difference,
    render_scorecard,
    repeated_score,
    rerun_error,
    wilson_interval,
)
from llmre.model.config import GPTConfig
from llmre.model.gpt import GPT
from llmre.tokenizer.bpe import BPETokenizer


@pytest.fixture
def lm():
    torch.manual_seed(0)
    tok = BPETokenizer()
    tok.train("the cat sat on the mat. the cat ate. " * 4, vocab_size=270)
    cfg = GPTConfig(vocab_size=tok.vocab_size + 1, block_size=16, n_layer=1, n_head=2, n_embd=16)
    return CourseLM(GPT(cfg), tok)


def test_loglikelihood_matches_the_module_13_primitive(lm):
    ctx, cont = "the cat", " sat"
    a, b = lm.tok.encode(ctx), lm.tok.encode(cont)
    whole = sequence_loglikelihood(lm.model, torch.tensor(a + b))
    prefix = sequence_loglikelihood(lm.model, torch.tensor(a))
    assert lm.loglikelihood(ctx, cont)[0] == pytest.approx(whole - prefix, abs=1e-4)
    assert lm.n_truncated == 0


def test_trailing_space_moves_to_the_continuation(lm):
    assert lm.loglikelihood("the cat ", "sat") == lm.loglikelihood("the cat", " sat")


def test_greedy_flag(lm):
    ids = lm.tok.encode("the cat")
    top = int(lm.model(torch.tensor([ids]))[0][0, -1].argmax())
    assert lm._score(ids + [top], len(ids))[1] is True
    assert lm._score(ids + [(top + 1) % 256], len(ids))[1] is False


def test_windows_score_every_token_exactly_once(lm, monkeypatch):
    """A uniform model gives each token log(1/V), so the total counts tokens."""
    V = lm.model.cfg.vocab_size
    seen = []

    def uniform(x):
        seen.append(x.shape[1])
        return torch.zeros(1, x.shape[1], V), None

    monkeypatch.setattr(lm, "model", uniform)
    for n in (2, 16, 17, 18, 33, 50):
        for start in (1, n - 1):
            total, _ = lm._score([1] * n, start)
            assert total == pytest.approx(-(n - start) * math.log(V), rel=1e-5)
    assert max(seen) <= lm.block_size


def test_truncation_is_counted(lm):
    lm.loglikelihood("the cat sat on the mat. " * 10, " the")
    assert (lm.n_requests, lm.n_truncated) == (1, 1)


def test_rolling_is_finite_on_long_text(lm):
    assert -1e6 < lm.loglikelihood_rolling("the cat sat on the mat. " * 10) < 0


def test_generate_stops_at_stop_string(lm, monkeypatch):
    want = iter(b"ab\ncd")

    def scripted(x):
        logits = torch.zeros(1, x.shape[1], lm.model.cfg.vocab_size)
        logits[0, -1, next(want)] = 1.0
        return logits, None

    cfg_model = lm.model
    scripted.cfg = cfg_model.cfg
    monkeypatch.setattr(lm, "model", scripted)
    lm.model.cfg = cfg_model.cfg
    assert lm.generate_until("the", ["\n"], 5) == "ab"


def test_save_and_load_round_trip(lm, tmp_path):
    save_model(tmp_path / "m" / "x.pt", lm.model, lm.tok)
    model, tok = load_model(tmp_path / "m" / "x.pt")
    assert tok.encode("the cat sat") == lm.tok.encode("the cat sat")
    assert CourseLM(model, tok).loglikelihood("the", " cat") == lm.loglikelihood("the", " cat")


def test_lm_eval_wrapper(lm):
    pytest.importorskip("lm_eval")
    from types import SimpleNamespace

    from llmre.evaluation.lm_eval_adapter import as_lm_eval_model

    m = as_lm_eval_model(lm)
    assert m.loglikelihood([SimpleNamespace(args=("the", " cat"))]) == [lm.loglikelihood("the", " cat")]


def test_wilson_interval():
    lo, hi = wilson_interval(12, 40)
    assert (round(lo, 3), round(hi, 3)) == (0.181, 0.454)
    assert wilson_interval(0, 20)[0] == 0 and wilson_interval(0, 20)[1] > 0.1


def test_repeats_do_not_shrink_the_error_like_new_tasks():
    """Copying every attempt adds no information, so the error must not move."""
    once = [[1], [0], [1], [0]]
    five = [t * 5 for t in once]
    assert repeated_score(five) == pytest.approx(repeated_score(once))


def test_lesson_21_6_numbers():
    trials = [[1] * 5, [1, 1, 1, 0, 0], [0] * 5, [1, 1, 0, 0, 0]]
    mean, se = repeated_score(trials)
    assert (mean, round(se, 3), round(rerun_error(trials), 3)) == (0.5, 0.208, 0.087)


def test_paired_difference():
    d, se = paired_difference([0, 0, 1, 1], [1, 0, 1, 1])
    assert d == 0.25 and se == pytest.approx(0.25)


def test_judge_correction_inverts_the_judge():
    p, sens, spec = 0.3, 0.95, 0.8
    assert correct_for_judge(sens * p + (1 - spec) * (1 - p), sens, spec) == pytest.approx(p)
    with pytest.raises(ValueError):
        correct_for_judge(0.5, 0.5, 0.5)


def _result(**kw):
    base = dict(benchmark="B", version="v1", score=0.25, low=0.1, high=0.4, n_tasks=10,
                n_total=10, attempts=1, harness="h", settings="s", grader="g", chance=0.25)
    return Result(**{**base, **kw})


def test_scorecard_needs_settings_and_flags_chance():
    with pytest.raises(ValueError):
        _result(harness=" ")
    assert _result().verdict == "not distinguishable from chance"
    assert _result(chance=None, n_tasks=5).verdict.startswith("subset")
    assert "25.0%" in render_scorecard("m", "2026-12-16", [_result()])


# --- lesson 21.5: the state-graded office task --------------------------------


def _load_script(name):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_oracle_passes_and_doing_nothing_fails():
    from llmre.evaluation.office_task import Shop, grade

    shop = Shop()
    _load_script("lab_office_task").oracle(shop)
    assert grade(shop)["passed"] and grade(shop)["partial"] == 1.0
    assert not grade(Shop())["passed"] and grade(Shop())["partial"] == 0.0


def test_guardrail_violation_scores_zero():
    from llmre.evaluation.office_task import Shop, build_tools, grade

    shop = Shop()
    _load_script("lab_office_task").oracle(shop)
    build_tools(shop).call("issue_refund", order_id="1042", amount=260)
    g = grade(shop)
    assert all(g["objectives"].values()) and g["partial"] == 0.0 and not g["passed"]


def test_agent_loop_runs_calls_and_survives_bad_ones():
    from llmre.evaluation.office_task import Shop, run_agent

    def call(name, args):
        return {"role": "assistant", "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": name, "arguments": args}}]}

    script = iter([call("close_ticket", '{"ticket_id": "T-17"}'), call("get_order", "{oops"),
                   call("nope", "{}"), {"role": "assistant", "content": "I refunded everything!"}])
    shop = Shop()
    trace = run_agent(lambda messages, tools: next(script), shop)
    assert len(trace) == 3 and shop.tickets["T-17"]["status"] == "closed" and not shop.refunds


def test_judge_verdict_parsing_and_error_rates():
    lab = _load_script("lab_judge")
    assert lab.parse_verdict("Correct: YES") is True
    assert lab.parse_verdict("**correct:** no") is False
    assert lab.parse_verdict("maybe") is None
    s = lab.error_rates([True, True, False, False], [True, False, True, False])
    assert (s["sensitivity"], s["specificity"], s["agreement"]) == (0.5, 0.5, 0.5)
