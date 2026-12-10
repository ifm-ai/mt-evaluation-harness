"""Every multi-turn task, replayed against the gold Qwen3.5-4B run (see tests/gold.py).

For each task and each thinking configuration, the real task code builds every prompt (turn 2
and 3 from the replayed gold answers), and the records must match the gold records field by
field. CPU only: the tokenizer comes from the HF cache, vLLM is replaced by the replay.

Two configurations:
* effort=None   — the model args of the gold run itself;
* effort="high" — what the pipeline now sets for every default "think" checkpoint
  (chat_template_args={"reasoning_effort": "high"}). For Qwen3.5 the template ignores it,
  so the prompts must not change either.
"""

import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from mt_eval.model import MultiTurnLM
from mt_eval.tasks import get_task

from .conftest import BENCHMARK_PATH, GOLD_DIR, save_with_tracker
from .gold import GOLD_TASKS, ReplayLLM, asserted, compare_records, first_difference, load_gold

pytestmark = [pytest.mark.needs_gold, pytest.mark.needs_benchmarks]

EFFORTS = [None, "high"]
_RUNS = {}


@contextmanager
def replay_vllm(engine):
    """Make `from vllm import LLM, SamplingParams` resolve to the replay engine."""
    stub = ModuleType("vllm")
    stub.LLM = lambda **kwargs: engine
    stub.SamplingParams = lambda **kwargs: SimpleNamespace(**kwargs)
    previous = sys.modules.get("vllm")
    sys.modules["vllm"] = stub
    try:
        yield
    finally:
        if previous is None:
            sys.modules.pop("vllm", None)
        else:
            sys.modules["vllm"] = previous


@pytest.fixture(scope="module")
def gold():
    return load_gold(GOLD_DIR)


def run(task, effort, gold):
    """(our records as written to disk, replay engine) for one task/configuration, once."""
    if (task, effort) not in _RUNS:
        from transformers import AutoTokenizer

        records, config = gold
        model_args = dict(config["model_args"])
        if effort:
            model_args["chat_template_args"] = {"reasoning_effort": effort}
        tokenizer = AutoTokenizer.from_pretrained(model_args["pretrained"])
        engine = ReplayLLM(tokenizer, records[task], model_args["max_model_len"])
        with replay_vllm(engine):
            model = MultiTurnLM(**model_args)
            samples = get_task(task, benchmark_path=BENCHMARK_PATH).run(
                model, dict(config["gen_kwargs"])
            )
        with tempfile.TemporaryDirectory() as out_dir:
            written = save_with_tracker({task: samples}, Path(out_dir))[task]
        _RUNS[(task, effort)] = (written, engine)
    return _RUNS[(task, effort)]


# Baseline failures, recorded before the history refactor (strict: fixing one fails the
# run until it is removed from here).
# * multichallenge: the empty-tag wrap keeps a leading space the template would have trimmed
#   in 2 scripted assistant turns (docs 98, 214).
# * multi_if: a turn that never closed its thinking goes back into history as its raw trace
#   (up to ~262K tokens), which overflows the window and is silently left-truncated.
KNOWN_FAILURES = {
    ("multichallenge", "high"): "empty-tag wrap changes scripted-turn whitespace",
    ("multi_if", "high"): "unfinished traces are fed back as history content",
}

CELLS = [
    pytest.param(
        task,
        effort,
        id=f"{task}-effort={effort}",
        marks=[pytest.mark.xfail(reason=KNOWN_FAILURES[(task, effort)], strict=True)]
        if (task, effort) in KNOWN_FAILURES
        else [],
    )
    for task in GOLD_TASKS
    for effort in EFFORTS
]


@pytest.mark.parametrize("task, effort", CELLS)
def test_every_prompt_is_a_gold_prompt(task, effort, gold):
    """Each prompt we send must be one the gold run sent (else the replay has no answer)."""
    _, engine = run(task, effort, gold)
    assert not engine.misses, (
        f"{len(engine.misses)} prompts not in the gold run; first: "
        + first_difference(engine.misses[0], _closest_gold_prompt(engine.misses[0], gold[0][task]))
    )


@pytest.mark.parametrize("task, effort", CELLS)
def test_records_match_gold(task, effort, gold):
    """doc, target, prompt, gen args, response, hashes and metadata equal the gold records."""
    samples, _ = run(task, effort, gold)
    diffs = asserted(compare_records(samples, gold[0][task]))
    assert not diffs, {field: ids[:10] for field, ids in diffs.items()}


def _closest_gold_prompt(prompt, records):
    """The gold prompt sharing the longest prefix with `prompt`, for a readable diff."""
    def shared(other):
        return next((i for i, (a, b) in enumerate(zip(prompt, other)) if a != b), len(other))

    return max((r["arguments"]["gen_args_0"]["arg_0"] for r in records), key=shared)
