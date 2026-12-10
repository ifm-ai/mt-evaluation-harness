"""Generation follows the lm-eval fork's own vLLM rules (models/multiturn.py borrows them).

Checks that the borrowed members are the fork's, then drives the model args eval.py sets
(max_model_len incl. -1, truncation_side, min_gen_toks, log_completion_metadata, thinking) on
the dummy engine. CPU only: the tokenizer comes from the HF cache.
"""

import sys

import pytest

from mt_eval.models import multiturn
from mt_eval.models.dummy import DEFAULT_MAX_MODEL_LEN
from mt_eval.models.multiturn import _FORK_METHODS, MultiTurnLM

from .conftest import build_model

PRETRAINED = "Qwen/Qwen3-4B"
THINK = dict(enable_thinking=True, think_end_token="</think>")
LONG = [{"role": "user", "content": "word " * 200}]
GEN_KWARGS = {"until": ["<|im_end|>"], "do_sample": False, "max_gen_toks": 32}


def model(**model_args):
    try:
        return build_model(pretrained=PRETRAINED, **model_args)
    except OSError as error:  # not in the HF cache
        pytest.skip(f"{PRETRAINED} is not available offline: {error}")


def prompt_length(m, conversation=LONG):
    return len(m.tok_encode(m.apply_chat_template(conversation)))


# ── the fork's members, not copies ──────────────────────────────────────────────────

@pytest.mark.parametrize("name", _FORK_METHODS)
def test_member_is_the_forks_own(name):
    assert MultiTurnLM.__dict__[name] is multiturn._VLLM.__dict__[name]


def test_placeholder_vllm_modules_are_not_left_behind():
    """Without vLLM, its module is imported against placeholders that must not leak."""
    vllm = sys.modules.get("vllm")
    assert vllm is None or getattr(vllm, "__file__", None)


# ── window and budget (max_model_len, truncation_side, min_gen_toks) ────────────────

def test_budget_shrinks_to_the_window():
    m = model(max_model_len=4096, **THINK)
    (gen,) = m.generate_batch([LONG], GEN_KWARGS | {"max_gen_toks": 100_000}, task="t")
    meta = gen.metadata
    assert meta["max_model_len"] == 4096 and meta["requested_max_gen_toks"] == 100_000
    assert meta["max_gen_toks"] == 4096 - prompt_length(m)
    assert meta["prompt_truncated"] is False and meta["prompt_truncation_side"] is None


def test_a_prompt_that_does_not_fit_fails_without_truncation():
    m = model(max_model_len=64, **THINK)
    with pytest.raises(ValueError, match="Prompt truncation is disabled"):
        m.generate_batch([LONG], GEN_KWARGS, task="t")


@pytest.mark.parametrize("side", ["left", "right", "middle"])
def test_truncation_leaves_exactly_min_gen_toks(side):
    m = model(max_model_len=64, truncation_side=side, min_gen_toks=8, **THINK)
    (gen,) = m.generate_batch([LONG], GEN_KWARGS, task="t")
    meta = gen.metadata
    assert meta["original_prompt_token_count"] == prompt_length(m)
    assert meta["prompt_token_count"] == 64 - 8 and meta["max_gen_toks"] == 8
    assert meta["prompt_truncated"] is True and meta["prompt_truncation_side"] == side


def test_auto_fit_window_is_read_from_the_engine():
    """max_model_len=-1 (eval.py's default for lm-eval): the engine picks the window."""
    m = model(max_model_len=-1, **THINK)
    assert m.max_length == DEFAULT_MAX_MODEL_LEN
    (gen,) = m.generate_batch([LONG], GEN_KWARGS, task="t")
    assert gen.metadata["max_model_len"] == DEFAULT_MAX_MODEL_LEN


# ── sampling and metadata ────────────────────────────────────────────────────────────

def test_only_eos_stops_the_engine_while_thinking():
    """Task stops would cut inside a trace; the fork sends only eos and cuts the answer later."""
    m = model(max_model_len=4096, **THINK)
    seen = []
    generate = m.model.generate
    m.model.generate = lambda inputs, params: seen.extend(params) or generate(inputs, params)
    m.generate_batch([LONG], GEN_KWARGS | {"until": ["STOP", "<|im_end|>"]}, task="t")
    assert seen[0].stop == [m._eos()] and seen[0].temperature == 0.0


def test_completion_metadata_can_be_left_out():
    m = model(max_model_len=4096, log_completion_metadata=False, **THINK)
    (gen,) = m.generate_batch([LONG], GEN_KWARGS, task="t")
    assert gen.logged is False and "reasoning" in gen.metadata  # history still gets the trace


@pytest.mark.parametrize(
    "model_args, message",
    [
        (dict(enable_thinking=True), "think_end_token is required"),
        (dict(truncation_side="top"), "truncation_side must be one of"),
        (dict(min_gen_toks=0), "min_gen_toks must be at least 1"),
    ],
)
def test_invalid_model_args_fail_like_the_fork(model_args, message):
    with pytest.raises(ValueError, match=message):
        model(**model_args)
