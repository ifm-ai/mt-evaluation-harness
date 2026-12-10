"""The exact commands eval.py builds for mt-eval tasks, run on the dummy engine.

The pipeline's own helpers (group_tasks_by_hyperparameters, create_eval_cmd; imported, never
modified) build every mt-eval command for a think and an instruct checkpoint; each runs
through mt-eval's CLI with `--model vllm` swapped for `--model dummy`, so every flag and model
arg eval.py emits is parsed and used. eval.py's `--dummy` command (no model args) runs too.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mt_eval.__main__ import main
from mt_eval.models.dummy import DEFAULT_MAX_MODEL_LEN

from .conftest import BENCHMARK_PATH, PIPELINE

pytestmark = [pytest.mark.needs_pipeline, pytest.mark.needs_benchmarks]

MT_TASKS = [
    "multichallenge",
    "mt_bench",
    "mt_bench_arabic",
    "multi_if",
    "aragen_12_24",
    "aragen_03_25",
]
LIMIT = 2


@pytest.fixture(scope="module")
def pipeline():
    sys.path.insert(0, str(PIPELINE))
    import yaml

    import configs
    import helpers

    profiles = yaml.safe_load((Path(PIPELINE) / "hyperparams.yaml").read_text())["configurations"]
    return SimpleNamespace(configs=configs, helpers=helpers, profile=profiles["optimized"])


def eval_args(pipeline, **overrides):
    """eval.py's parsed arguments, at their defaults."""
    c = pipeline.configs
    return SimpleNamespace(
        **{
            "truncation": "none",
            "min_gen_toks": c.DEFAULT_MIN_GEN_TOKS,
            "max_model_len": None,
            "max_gen_toks": None,
            "dtype": c.DTYPE,
            "seed": c.SEED,
            "gpu_mem_utilization": c.GPU_MEM_UTIL,
            "gpu_per_job": 1,
            "ignore_completion_metadata": False,
            "thinking_closing_tags": c.THINKING_CLOSING_TAGS,
            "temperature": None,
            "gen_args": None,
            "limit": LIMIT,
            "lm_eval_verbosity": "INFO",
            "system_instruction": None,
            "include_path": None,
            "slurm": None,
            **overrides,
        }
    )


def routable(pipeline):
    """The mt-eval tasks the pipeline knows (it raises for the others)."""
    c = pipeline.configs
    return [t for t in MT_TASKS if t in c.AR_TASKS or t in c.EN_TASKS]


def run(cmd, out_dir, monkeypatch):
    """Run an eval.py command through mt-eval's CLI on the dummy engine; {task: records}."""
    argv = ["mt_eval", *cmd[1:]]
    argv[argv.index("--model") + 1] = "dummy"
    argv[argv.index("--output_path") + 1] = str(out_dir / "results.json")
    argv += ["--benchmark_path", str(BENCHMARK_PATH)]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    tasks = cmd[cmd.index("--tasks") + 1].split(",")
    written = {}
    for task in tasks:
        (path,) = out_dir.glob(f"samples_{task}_[0-9]*.jsonl")
        with open(path, encoding="utf-8") as fin:
            written[task] = [json.loads(line) for line in fin if line.strip()]
    return written


@pytest.mark.parametrize(
    "ckpt_type, ckpt, overrides, window",
    [
        ("think", "Qwen/Qwen3.5-4B", {}, DEFAULT_MAX_MODEL_LEN),
        ("instruct", "inception42/Jais-3-0.9B", {}, DEFAULT_MAX_MODEL_LEN),
        ("think", "Qwen/Qwen3.5-4B", {"max_model_len": -1}, DEFAULT_MAX_MODEL_LEN),
        ("think", "Qwen/Qwen3.5-4B", {"max_model_len": 16384}, 16384),
        ("think", "Qwen/Qwen3.5-4B", {"truncation": "left", "min_gen_toks": 512}, DEFAULT_MAX_MODEL_LEN),
    ],
    ids=["think", "instruct-jais3", "max-model-len-auto", "max-model-len-16k", "truncation-left"],
)
def test_every_eval_py_command_runs(
    pipeline, tmp_path, monkeypatch, ckpt_type, ckpt, overrides, window
):
    args = eval_args(pipeline, **overrides)
    groups = pipeline.helpers.group_tasks_by_hyperparameters(
        routable(pipeline), ckpt_type, ckpt, pipeline.profile, args
    )
    for i, ((harness, model_args, gen_args), tasks) in enumerate(groups):
        assert harness == "mt_eval"
        sent = json.loads(model_args)
        # eval.py's window and prompt-fitting flags reach mt-eval
        assert sent["max_model_len"] == (args.max_model_len or -1)
        assert (sent["truncation_side"], sent["min_gen_toks"]) == (args.truncation, args.min_gen_toks)
        cmd = pipeline.helpers.create_eval_cmd(
            tasks, harness, model_args, gen_args, tmp_path,
            seed=args.seed, limit=args.limit, lm_eval_verbosity=args.lm_eval_verbosity,
            system_instruction=args.system_instruction, include_path=args.include_path,
        )
        written = run(cmd, tmp_path / str(i), monkeypatch)
        for task, records in written.items():
            assert records, task
            for record in records:
                meta = record["generation_metadata"][0][0]
                assert meta["max_model_len"] == window, task
                assert meta["think_end_token"] == sent["think_end_token"]
                assert meta["requested_max_gen_toks"] >= meta["max_gen_toks"]


def test_eval_py_dummy_command_runs(pipeline, tmp_path, monkeypatch):
    """eval.py --dummy: no model args and no gen kwargs (lm-eval's dummy tokenizer)."""
    args = eval_args(pipeline)
    cmd = pipeline.helpers.create_eval_cmd(
        routable(pipeline), "mt_eval", None, None, tmp_path, model="dummy",
        seed=args.seed, limit=args.limit, lm_eval_verbosity=args.lm_eval_verbosity,
    )
    written = run(cmd, tmp_path, monkeypatch)
    assert all(written.values())
    (results,) = tmp_path.glob("results_*.json")
    config = json.loads(results.read_text(encoding="utf-8"))["config"]
    from lm_eval.models.dummy import DummyLM

    assert config["model_args"]["pretrained"] == DummyLM.tokenizer_name
