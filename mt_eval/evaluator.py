"""Run tasks on a model and assemble the results, like lm_eval.evaluator.

The CLI (__main__) parses arguments, builds the model and saves; this module only generates and
builds the two things lm-eval's EvaluationTracker writes: the results dict and the per-task
sample records.
"""

import time

from .io import build_results_dict
from .tasks import get_task


def load_tasks(task_names: list, benchmark_path=None, limit: int = None) -> list:
    """The tasks, in order, with their data already read (raises if any file is missing)."""
    tasks = [get_task(name, benchmark_path=benchmark_path, limit=limit) for name in task_names]
    for task in tasks:
        task.docs()
    return tasks


def evaluate(
    model,
    tasks: list,
    gen_kwargs: dict,
    config_block: dict,
    start_unix: float = None,
):
    """(results dict, {task: sample records}) for `tasks` (from load_tasks), in order."""
    start_unix = time.time() if start_unix is None else start_unix
    samples_by_task, task_results, task_configs = {}, {}, {}
    task_versions, higher_is_better, n_samples = {}, {}, {}
    for task in tasks:
        name = task.NAME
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
    return results, samples_by_task
