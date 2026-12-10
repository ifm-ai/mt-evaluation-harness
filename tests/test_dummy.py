"""`--model dummy`: the real CLI, tasks, template and writer on CPU, with no model weights.

Runs `python -m mt_eval` in-process for every task and checks the files it writes: record
counts on the full benchmarks, the gold run's record and metadata layout, self-conditioned
turns, and the unfinished-trace path when the token budget cuts every turn short.
"""

import json
import sys

import pytest

from mt_eval.__main__ import main

from .conftest import BENCHMARK_PATH, GOLD_DIR, PIPELINE
from .gold import FORK_ADDED_KEYS, GOLD_TASKS, load_gold

pytestmark = pytest.mark.needs_benchmarks

sys.path.insert(0, str(PIPELINE))
try:
    from configs import THINKING_CLOSING_TAGS
except ImportError:  # pragma: no cover - outside the pipeline repo
    THINKING_CLOSING_TAGS = r"</think>|</ifm\|think_faster>|</ifm\|think>"

# records per task on the full benchmarks (MT-Bench: 2 per question; Multi-IF: 1 per turn)
FULL_COUNTS = {
    "multichallenge": 273,
    "mt_bench": 160,
    "mt_bench_arabic": 160,
    "multi_if": 2714,
    "aragen_12_24": 279,
    "aragen_03_25": 340,
}

QWEN_THINK = {
    "pretrained": "Qwen/Qwen3.5-4B",
    "enable_thinking": True,
    "chat_template_args": {"reasoning_effort": "high"},
    "think_end_token": THINKING_CLOSING_TAGS,
    "log_completion_metadata": True,
    "max_model_len": 262144,
}
JAIS_LOW = {
    "pretrained": "inception42/Jais-3-0.9B",
    "enable_thinking": True,
    "chat_template_args": {"reasoning_effort": "low"},
    "think_end_token": THINKING_CLOSING_TAGS,
    "log_completion_metadata": True,
    "max_model_len": 32768,
    "trust_remote_code": True,
}


def run_cli(tmp_path, model_args, gen_kwargs, limit=None, monkeypatch=None):
    """Run the CLI with --model dummy; return {task: records} as written."""
    argv = [
        "mt_eval",
        "--model", "dummy",
        "--model_args", json.dumps(model_args),
        "--gen_kwargs", gen_kwargs,
        "--tasks", ",".join(GOLD_TASKS),
        "--output_path", str(tmp_path / "results.json"),
        "--benchmark_path", str(BENCHMARK_PATH),
        "--apply_chat_template", "--log_samples",
    ] + (["--limit", str(limit)] if limit else [])
    monkeypatch.setattr(sys, "argv", argv)
    main()
    written = {}
    for task in GOLD_TASKS:
        (path,) = tmp_path.glob(f"samples_{task}_[0-9]*.jsonl")  # not mt_bench_arabic for mt_bench
        with open(path, encoding="utf-8") as fin:
            written[task] = [json.loads(line) for line in fin if line.strip()]
    (results,) = tmp_path.glob("results_*.json")
    return written, json.loads(results.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def qwen_full(tmp_path_factory):
    monkeypatch = pytest.MonkeyPatch()
    try:
        return run_cli(
            tmp_path_factory.mktemp("qwen"),
            QWEN_THINK,
            "temperature=1.0,do_sample=True,max_gen_toks=262144",
            monkeypatch=monkeypatch,
        )
    finally:
        monkeypatch.undo()


def test_full_run_writes_every_record(qwen_full):
    written, results = qwen_full
    assert {task: len(records) for task, records in written.items()} == FULL_COUNTS
    assert set(results["results"]) == set(GOLD_TASKS)
    assert results["model_source"] == "dummy"


@pytest.mark.needs_gold
def test_records_have_the_gold_layout(qwen_full):
    """Same record keys and metadata keys, in the same order, as the gold run's files, plus
    the keys the fork adds (FORK_ADDED_KEYS)."""
    written, _ = qwen_full
    gold, _ = load_gold(GOLD_DIR)
    for task in GOLD_TASKS:
        ours, theirs = written[task][0], gold[task][0]
        assert list(ours) == list(theirs), task
        assert list(ours["arguments"]["gen_args_0"]) == ["arg_0", "arg_1"], task
        assert [k for k in ours["generation_metadata"][0][0] if k not in FORK_ADDED_KEYS] == list(
            theirs["generation_metadata"][0][0]
        ), task


def test_turn_two_carries_the_models_own_turn_one_answer(qwen_full):
    written, _ = qwen_full
    first, second = written["mt_bench"][0], written["mt_bench"][1]
    assert first["resps"][0][0].startswith("dummy answer")
    assert first["resps"][0][0] in second["arguments"]["gen_args_0"]["arg_0"]
    # Qwen's template drops earlier reasoning: the trace must not be in the turn-2 prompt
    assert "dummy reasoning" not in second["arguments"]["gen_args_0"]["arg_0"].rsplit(
        "<|im_start|>user", 1
    )[0]


def test_jais_history_keeps_the_trace_in_the_efforts_own_block(tmp_path, monkeypatch):
    """ifm template (Jais-3): every history turn needs a thinking field, rendered in the tag
    the low-effort prompt opens."""
    written, _ = run_cli(
        tmp_path, JAIS_LOW, "temperature=1.0,do_sample=True,max_gen_toks=4096",
        limit=3, monkeypatch=monkeypatch,
    )
    prompt = written["mt_bench"][1]["arguments"]["gen_args_0"]["arg_0"]
    assert "<ifm|think_faster>\ndummy reasoning" in prompt
    assert "</ifm|think_faster>dummy answer" in prompt
    assert "<think>" not in prompt


def test_cut_off_turns_go_back_without_an_answer(tmp_path, monkeypatch):
    """A 3-token budget cuts every turn inside its trace: no closing tag, finish_reason
    "length", an empty answer, and an empty assistant turn in the next turn's history."""
    written, _ = run_cli(
        tmp_path, QWEN_THINK, "temperature=1.0,do_sample=True,max_gen_toks=3",
        limit=2, monkeypatch=monkeypatch,
    )
    for task, records in written.items():
        for record in records:
            metadata = record["generation_metadata"][0][0]
            assert metadata["finish_reason"] == "length", task
            assert metadata["has_think_end_token"] is False, task
    second = written["mt_bench"][1]["arguments"]["gen_args_0"]["arg_0"]
    assert "<|im_start|>assistant\n<|im_end|>" in second
