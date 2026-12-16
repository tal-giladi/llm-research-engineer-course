"""Connect the course GPT to EleutherAI's lm-evaluation-harness (lesson 21.2).

The harness never looks inside a model. It asks three questions, and any object
that answers them can be evaluated on every task the harness ships:

* ``loglikelihood(context, continuation)``: how probable is this continuation?
  Used by multiple-choice tasks (HellaSwag, ARC).
* ``loglikelihood_rolling(text)``: how probable is this whole text? Used for
  perplexity.
* ``generate_until(context, stop)``: what do you write next? Used by GSM8K and
  every task that reads a free-text answer.

:class:`CourseLM` answers them without importing the harness, so it is testable
on its own. :func:`as_lm_eval_model` wraps it in the harness's ``LM`` class.

Checked against lm-eval 0.4.13.
"""

from __future__ import annotations

from pathlib import Path

import torch

from llmre.evaluation.metrics import log_softmax
from llmre.model.config import GPTConfig
from llmre.model.gpt import GPT
from llmre.tokenizer.bpe import BPETokenizer


def save_model(path: str | Path, model: GPT, tokenizer: BPETokenizer) -> None:
    """Write weights, config and tokenizer merges to one file.

    Evaluation needs all three: the weights are meaningless without the shape
    they belong to and the exact tokenizer that produced the training ids.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": dict(vars(model.cfg)),
            "model": model.state_dict(),
            "merges": [[a, b, new] for (a, b), new in tokenizer.merges.items()],
        },
        path,
    )


def load_model(path: str | Path) -> tuple[GPT, BPETokenizer]:
    """Inverse of :func:`save_model`. Returns the model on CPU in eval mode."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**blob["config"]))
    model.load_state_dict(blob["model"])
    model.eval()
    tok = BPETokenizer()
    for a, b, new in blob["merges"]:  # merge order matters, and a list keeps it
        tok.merges[(a, b)] = new
        tok.vocab[new] = tok.vocab[a] + tok.vocab[b]
    return model, tok


class CourseLM:
    """Answers the harness's three questions for a :class:`~llmre.model.gpt.GPT`.

    Args:
        model: the GPT. Its ``cfg.block_size`` is the hard context limit.
        tokenizer: object with ``encode(str) -> list[int]`` and
            ``decode(list[int]) -> str``.
        eot_id: separator id used as the first context token when a text has
            none. The capstone uses ``tokenizer.vocab_size``.

    Attributes:
        n_requests: requests answered so far.
        n_truncated: how many of them did not fit in ``block_size``, so the model
            answered without seeing the start of the prompt. Report it next to
            every score: a truncated question is not the question you meant to ask.
    """

    def __init__(self, model: GPT, tokenizer: BPETokenizer, eot_id: int | None = None):
        self.model = model.eval()
        self.tok = tokenizer
        self.eot_id = tokenizer.vocab_size if eot_id is None else eot_id
        self.block_size = model.cfg.block_size
        self.device = next(model.parameters()).device
        self.n_requests = 0
        self.n_truncated = 0

    @torch.no_grad()
    def _score(self, ids: list[int], start: int) -> tuple[float, bool]:
        """Log-probability of ``ids[start:]`` given everything before it.

        Works in windows of at most ``block_size`` input tokens. Each target token
        is scored exactly once, with as much left context as its window holds.

        Returns:
            ``(sum of log-probs in nats, is_greedy)``. ``is_greedy`` is ``True``
            when every target token was also the model's top choice.
        """
        total, greedy = 0.0, True
        T = self.block_size
        pos = start
        while pos < len(ids):
            # Inputs are ids[left:end-1] and predict ids[left+1:end].
            end = min(len(ids), max(pos + 1, min(pos + T, len(ids))))
            left = max(0, end - 1 - T)
            x = torch.tensor([ids[left : end - 1]], dtype=torch.long, device=self.device)
            logits = self.model(x)[0][0]  # (T', V)
            rows = logits[pos - 1 - left :]  # predictions for ids[pos:end]
            target = torch.tensor(ids[pos:end], dtype=torch.long, device=self.device)
            logp = log_softmax(rows)
            total += float(logp[torch.arange(len(target)), target].sum())
            greedy = greedy and bool((rows.argmax(-1) == target).all())
            pos = end
        return total, greedy

    def loglikelihood(self, context: str, continuation: str) -> tuple[float, bool]:
        """``log p(continuation | context)`` in nats, and whether it is greedy."""
        # Keep the space with the continuation: "Answer:" + " yes", not "Answer: " + "yes".
        n_space = len(context) - len(context.rstrip())
        if n_space:
            continuation = context[-n_space:] + continuation
            context = context[:-n_space]
        ctx = self.tok.encode(context) or [self.eot_id]
        cont = self.tok.encode(continuation)
        self.n_requests += 1
        self.n_truncated += len(ctx) + len(cont) - 1 > self.block_size
        return self._score(ctx + cont, start=len(ctx))

    def loglikelihood_rolling(self, text: str) -> float:
        """Log-probability of a whole text, its first token included."""
        self.n_requests += 1
        return self._score([self.eot_id] + self.tok.encode(text), start=1)[0]

    @torch.no_grad()
    def generate_until(self, context: str, until: list[str], max_new_tokens: int = 64) -> str:
        """Greedy continuation of ``context``, cut at the first stop string."""
        ids = self.tok.encode(context) or [self.eot_id]
        self.n_requests += 1
        self.n_truncated += len(ids) > self.block_size
        new: list[int] = []
        text = ""
        for _ in range(max_new_tokens):
            x = torch.tensor([(ids + new)[-self.block_size :]], device=self.device)
            nxt = int(self.model(x)[0][0, -1].argmax())
            if nxt == self.eot_id:
                break
            new.append(nxt)
            text = self.tok.decode(new)
            hits = [text.find(s) for s in until if s and s in text]
            if hits:
                return text[: min(hits)]
        return text


def as_lm_eval_model(course_lm: CourseLM):
    """Wrap a :class:`CourseLM` as an ``lm_eval.api.model.LM`` instance.

    Needs ``pip install "lm-eval[hf]"``. Pass the result to
    ``lm_eval.simple_evaluate(model=...)``.
    """
    from lm_eval.api.model import LM

    class _Adapter(LM):
        def loglikelihood(self, requests):
            return [course_lm.loglikelihood(*r.args) for r in requests]

        def loglikelihood_rolling(self, requests):
            return [course_lm.loglikelihood_rolling(r.args[0]) for r in requests]

        def generate_until(self, requests):
            out = []
            for r in requests:
                context, kw = r.args
                until = kw.get("until") or []
                until = [until] if isinstance(until, str) else until
                out.append(
                    course_lm.generate_until(context, until, int(kw.get("max_gen_toks", 64)))
                )
            return out

    return _Adapter()
