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

import tempfile
from pathlib import Path

import pytest

from mt_eval.tasks import get_task

from .conftest import BENCHMARK_PATH, GOLD_DIR, build_model, save_with_tracker
from .gold import (
    GOLD_TASKS,
    ReplayLLM,
    asserted,
    compare_records,
    first_difference,
    load_gold,
)

pytestmark = [pytest.mark.needs_gold, pytest.mark.needs_benchmarks]

EFFORTS = [None, "high"]
_RUNS = {}


@pytest.fixture(scope="module")
def gold():
    return load_gold(GOLD_DIR)


def run(task, effort, gold):
    """(our records as written to disk, replay engine) for one task/configuration, once."""
    if (task, effort) not in _RUNS:
        records, config = gold
        model_args = dict(config["model_args"])
        if effort:
            model_args["chat_template_args"] = {"reasoning_effort": effort}
        model = build_model(**model_args)
        model.model = engine = ReplayLLM(model, records[task])
        samples = get_task(task, benchmark_path=BENCHMARK_PATH).run(
            model, dict(config["gen_kwargs"])
        )
        with tempfile.TemporaryDirectory() as out_dir:
            written = save_with_tracker({task: samples}, Path(out_dir))[task]
        _RUNS[(task, effort)] = (written, engine)
    return _RUNS[(task, effort)]


CELLS = [
    pytest.param(task, effort, id=f"{task}-effort={effort}")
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


@pytest.mark.parametrize("task, effort", CELLS)
def test_fork_metadata_matches_the_run(task, effort, gold):
    """The keys the fork adds (FORK_ADDED_KEYS) describe this run: the gold window and
    budget, nothing cut, and `truncated` exactly for the traces stopped by length."""
    samples, _ = run(task, effort, gold)
    records, config = gold
    window = config["model_args"]["max_model_len"]
    requested = config["gen_kwargs"]["max_gen_toks"]
    for mine, theirs in zip(samples, records[task]):
        meta, gold_meta = mine["generation_metadata"][0][0], theirs["generation_metadata"][0][0]
        expected = {
            "truncated": gold_meta["has_think_end_token"] is False
            and gold_meta["finish_reason"] == "length",
            "max_model_len": window,
            "original_prompt_token_count": meta["prompt_token_count"],
            "prompt_truncated": False,
            "prompt_truncation_side": None,
            "requested_max_gen_toks": requested,
            "max_gen_toks": min(requested, window - meta["prompt_token_count"]),
        }
        assert {k: meta[k] for k in expected} == expected, theirs["doc_id"]
        assert meta["token_count_method"] in (
            "delimiter_ids", "decode_offsets", "retokenized", "generated_token_count"
        )


def _closest_gold_prompt(prompt, records):
    """The gold prompt sharing the longest prefix with `prompt`, for a readable diff."""
    def shared(other):
        return next((i for i, (a, b) in enumerate(zip(prompt, other)) if a != b), len(other))

    return max((r["arguments"]["gen_args_0"]["arg_0"] for r in records), key=shared)
