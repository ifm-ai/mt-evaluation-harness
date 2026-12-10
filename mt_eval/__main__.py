"""CLI — mirrors the lm-eval invocation the pipeline builds (helpers.create_lm_eval_cmd),
so the pipeline can route a multi-turn task here by swapping the executable only:

    python -m mt_eval \
        --model vllm \
        --model_args '{"pretrained": ..., "enable_thinking": ..., ...}' \
        --gen_kwargs 'temperature=1.0,do_sample=True,top_p=0.95,...,max_gen_toks=32768' \
        --tasks mt_bench,mt_bench_arabic,multichallenge \
        --output_path <ckpt_results_dir>/results.json \
        --apply_chat_template --log_samples --seed 42 [--limit N]

Unused-but-accepted lm-eval flags (--batch_size, --device, --verbosity,
--confirm_run_unsafe_code, ...) are recorded in the results config block and otherwise
ignored: vLLM continuous batching handles scheduling, and multi-turn tasks are always
chat-templated.
"""

import argparse
import time

from lm_eval.loggers import EvaluationTracker
from lm_eval.utils import simple_parse_args_string

from .io import build_results_dict
from .model import MultiTurnLM, parse_model_args
from .tasks import TASK_REGISTRY, get_task


def parse_args():
    parser = argparse.ArgumentParser(
        prog="mt_eval", description="Multi-turn, LLM-judged benchmark generation harness"
    )
    parser.add_argument(
        "--model",
        default="vllm",
        choices=["vllm", "dummy"],
        help="vllm, or dummy: a CPU stand-in for the vLLM engine (no GPU, no weights) that runs "
        "the real tokenizer, chat template and task code",
    )
    parser.add_argument(
        "--model_args",
        required=True,
        help="JSON object (as built by the pipeline's helpers.get_model_args) or lm-eval csv k=v",
    )
    parser.add_argument(
        "--gen_kwargs", default="", help="lm-eval csv k=v, e.g. 'temperature=1.0,do_sample=True'"
    )
    parser.add_argument(
        "--tasks",
        required=True,
        help=f"comma-separated; available: {','.join(sorted(TASK_REGISTRY))}",
    )
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--benchmark_path",
        default=None,
        help="override LOCAL_BENCHMARK_PATH (default /jais3/data/jais_2/benchmarks)",
    )
    # lm-eval compatibility flags
    parser.add_argument("--apply_chat_template", action="store_true")
    parser.add_argument("--system_instruction", type=str, default=None)
    parser.add_argument("--log_samples", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--confirm_run_unsafe_code", action="store_true")
    parser.add_argument("--batch_size", default="auto")
    parser.add_argument("--device", default=None)
    parser.add_argument("--verbosity", default="INFO")
    return parser.parse_args()


def main():
    args = parse_args()
    start_unix = time.time()
    # starts the evaluation timer, like lm-eval's CLI
    tracker = EvaluationTracker(output_path=args.output_path)

    model_args = parse_model_args(args.model_args)
    gen_kwargs = simple_parse_args_string(args.gen_kwargs) if args.gen_kwargs else {}
    task_names = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for name in task_names:
        if name not in TASK_REGISTRY:
            raise SystemExit(
                f"Unknown task {name!r}. Available: {sorted(TASK_REGISTRY)}"
            )
    if not args.apply_chat_template:
        print(
            "[mt_eval] NOTE: multi-turn tasks are always chat-templated "
            "(--apply_chat_template implied)",
            flush=True,
        )

    # --trust_remote_code / --seed behave like lm-eval: folded into the model args
    if args.trust_remote_code:
        model_args["trust_remote_code"] = True
    model_args.setdefault("seed", args.seed)

    model = MultiTurnLM(
        engine=args.model, system_instruction=args.system_instruction, **model_args
    )

    samples_by_task, task_results, task_configs = {}, {}, {}
    task_versions, higher_is_better, n_samples = {}, {}, {}
    for name in task_names:
        task = get_task(name, benchmark_path=args.benchmark_path, limit=args.limit)
        samples = task.run(model, gen_kwargs)
        samples_by_task[name] = samples
        # MT-Bench emits 2 records per question; n-samples counts records, like lm-eval
        # counts requests' docs
        task_results[name] = task.results_entry(len(samples))
        task_configs[name] = task.task_config()
        task_versions[name] = task.VERSION
        higher_is_better[name] = task.higher_is_better()
        n_samples[name] = {"original": len(samples), "effective": len(samples)}
        print(f"[mt_eval] {name}: {len(samples)} sample records", flush=True)

    config_block = {
        "model": args.model,
        "model_args": model_args,
        "batch_size": str(args.batch_size),
        "batch_sizes": [],
        "device": args.device,
        "use_cache": None,
        "limit": args.limit,
        "bootstrap_iters": 100000,
        "gen_kwargs": gen_kwargs,
        "random_seed": args.seed,
        "numpy_seed": args.seed,
        "torch_seed": args.seed,
        "fewshot_seed": args.seed,
    }
    results = build_results_dict(
        model,
        task_results=task_results,
        task_configs=task_configs,
        task_versions=task_versions,
        higher_is_better=higher_is_better,
        n_samples=n_samples,
        config_block=config_block,
        start_unix=start_unix,
    )

    chat_template = model.tokenizer.chat_template
    tracker.general_config_tracker.log_experiment_args(
        model_source=args.model,
        model_args=model_args,
        system_instruction=args.system_instruction,
        chat_template=chat_template if isinstance(chat_template, str) else None,
        fewshot_as_multiturn=False,
    )
    tracker.save_results_aggregated(results=results, samples=samples_by_task)
    for name in task_names:
        tracker.save_results_samples(task_name=name, samples=samples_by_task[name])
    print(f"[mt_eval] wrote results and samples to {args.output_path}", flush=True)


if __name__ == "__main__":
    main()
