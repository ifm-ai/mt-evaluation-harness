"""Shared fixtures and markers for the mt_eval test suite.

Three tiers, so the fast tier runs anywhere:

* unmarked        — pure unit tests. No GPU, no cluster paths, no network.
* needs_benchmarks — reads the real benchmark files under LOCAL_BENCHMARK_PATH.
* needs_pipeline   — imports the parent jais-3-evals repo (configs, judge_registry).
* needs_checkpoints — loads a real tokenizer from /jais3 (still CPU-only, no vLLM).

Marked tests skip themselves when what they need is absent, so a plain `pytest` is green
off-cluster and the same command exercises everything on it.
"""

import json
import os
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parent.parent
PIPELINE = HARNESS.parent  # the jais-3-evals repo root, when we are a submodule of it
FORK = PIPELINE / "lm-evaluation-harness"  # the lm-eval fork the pipeline ships
TESTDATA = Path(__file__).resolve().parent / "testdata"

# Import mt_eval from this checkout rather than whichever copy pip installed, so the tests
# validate the code you are editing. Mirrors the PYTHONPATH override documented in README.
# Likewise import lm_eval from the sibling fork, which is what the pipeline installs.
for path in (FORK, HARNESS):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

BENCHMARK_PATH = Path(
    os.environ.get("LOCAL_BENCHMARK_PATH", "/jais3/data/jais_2/benchmarks")
)

# Gold labels: a real Qwen3.5-4B (thinking) run of every multi-turn task. The gold tests
# replay its completions and check that our prompts and records reproduce it.
GOLD_DIR = Path(
    os.environ.get(
        "MT_EVAL_GOLD_DIR",
        "/lustre/scratch/users/mostafa.awad/jais3/test_benchmarks/Qwen/Qwen3.5-4B_thinking_high",
    )
)

# Hub tokenizers whose chat templates the history tests render (CPU only). One per template
# family the pipeline evaluates; absent ones are skipped.
TEMPLATE_MODELS = [
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3-4B",
    "inception42/Jais-3-0.9B",
    "IFM/K2-Horizon-7B",
    "LLM360/K2-Think-V2",
    "LLM360/K2-V2-Instruct",
    "allenai/Olmo-3-32B-Think",
    "google/gemma-4-E4B-it",
    "TheFinAI/Fin-o1-14B",
]


def save_with_tracker(samples_by_task: dict, out_dir: Path, results: dict = None) -> dict:
    """Write records through lm-eval's EvaluationTracker, as mt_eval's CLI does, and read
    the samples files back: {task: [record, ...]} exactly as they land on disk."""
    import copy

    from lm_eval.loggers import EvaluationTracker

    samples_by_task = copy.deepcopy(samples_by_task)  # the tracker sanitizes in place
    tracker = EvaluationTracker(output_path=str(out_dir / "results.json"))
    tracker.general_config_tracker.log_experiment_args(
        model_source="test", model_args={"pretrained": "test/model"},
        system_instruction=None, chat_template=None, fewshot_as_multiturn=False,
    )
    tracker.save_results_aggregated(
        results=results or {"results": {t: {} for t in samples_by_task}},
        samples=samples_by_task,
    )
    loaded = {}
    for task, samples in samples_by_task.items():
        tracker.save_results_samples(task_name=task, samples=samples)
        path = out_dir / f"samples_{task}_{tracker.date_id}.jsonl"
        # iterate the file, not str.splitlines(): texts may hold U+2028 and similar, which
        # splitlines() treats as line breaks but the writer does not escape
        with open(path, encoding="utf-8") as fin:
            loaded[task] = [json.loads(line) for line in fin if line.strip()]
    return loaded


def _judge_importable() -> bool:
    if str(PIPELINE) not in sys.path:
        sys.path.insert(0, str(PIPELINE))
    try:
        import judge_registry.utils  # noqa: F401
    except Exception:
        return False
    return True

# One checkpoint per template family: ifm/bbq, and xllm/sft.
FAMILY_CKPTS = [
    "/jais3/checkpoints/bbq-4b-mid3_v3-final",
    "/jais3/checkpoints/jais3_experiments/sft_eval/"
    "A8_A8x5c17191lbWikipedia_cb_sft_reasoningv9.1_globalShuffle_checkpoint_5521_to_hf",
]


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "needs_benchmarks: requires the benchmark data under LOCAL_BENCHMARK_PATH"
    )
    config.addinivalue_line(
        "markers", "needs_pipeline: requires the parent jais-3-evals repo on sys.path"
    )
    config.addinivalue_line(
        "markers", "needs_checkpoints: requires a real tokenizer from /jais3/checkpoints"
    )
    config.addinivalue_line(
        "markers", "needs_gold: requires the gold samples under MT_EVAL_GOLD_DIR"
    )
    config.addinivalue_line(
        "markers", "needs_judge: requires an importable judge_registry (torch, vllm)"
    )


def pytest_collection_modifyitems(config, items):
    """Skip a marked test when its prerequisite is missing, with the reason spelled out."""
    have_benchmarks = BENCHMARK_PATH.is_dir()
    have_pipeline = (PIPELINE / "configs.py").is_file()
    have_gold = GOLD_DIR.is_dir()
    have_judge = None  # resolved lazily: importing the judge is slow
    for item in items:
        if "needs_gold" in item.keywords and not have_gold:
            item.add_marker(pytest.mark.skip(reason=f"no gold samples at {GOLD_DIR}"))
        if "needs_judge" in item.keywords:
            if have_judge is None:
                have_judge = _judge_importable()
            if not have_judge:
                item.add_marker(pytest.mark.skip(reason="judge_registry is not importable here"))
        if "needs_benchmarks" in item.keywords and not have_benchmarks:
            item.add_marker(pytest.mark.skip(reason=f"no benchmark data at {BENCHMARK_PATH}"))
        if "needs_pipeline" in item.keywords and not have_pipeline:
            item.add_marker(pytest.mark.skip(reason=f"no jais-3-evals repo at {PIPELINE}"))
        if "needs_checkpoints" in item.keywords:
            missing = [p for p in FAMILY_CKPTS if not Path(p).exists()]
            if missing:
                item.add_marker(
                    pytest.mark.skip(reason=f"checkpoint not present: {missing[0]}")
                )


@pytest.fixture(scope="session")
def reference_records():
    """The vendored lm-eval reference records — the output-faithfulness contract.

    Trimmed from a real fork run (originally /scratch/mostafa.awad/sample.jsonl) to one
    non-thinking and one thinking record, copied verbatim: key ORDER and the sha256 hashes
    are what we assert against, so this file must never be reformatted or re-sorted.
    """
    path = TESTDATA / "reference_sample.jsonl"
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert records, f"no records in {path}"
    return records


@pytest.fixture(scope="session")
def reference_non_thinking(reference_records):
    return next(
        r for r in reference_records if "reasoning" not in r["generation_metadata"][0][0]
    )


@pytest.fixture(scope="session")
def reference_thinking(reference_records):
    return next(r for r in reference_records if "reasoning" in r["generation_metadata"][0][0])


@pytest.fixture
def pipeline_on_path():
    """Put the parent repo on sys.path for the tests that assert its contracts."""
    if str(PIPELINE) not in sys.path:
        sys.path.insert(0, str(PIPELINE))
    return PIPELINE
