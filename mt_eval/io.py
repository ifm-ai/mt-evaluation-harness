"""Output layer — the lm-evaluation-harness fork's own record and results format.

Everything the downstream pipeline (judge_vllm.py, merge_results.py, the dashboard) consumes
must look as if the fork had written it, so the files are written by the fork's own
``EvaluationTracker`` (see __main__): it sanitizes the records, resolves ``--output_path``,
computes the task hashes and adds the general config, exactly as for an lm-eval run.

This module only builds the two inputs the tracker expects, in the shape lm-eval's evaluator
builds them:

* ``make_sample_record`` — one logged sample (lm_eval/evaluator.py, ``example``), with
  ``arguments`` still the list of request args the tracker turns into ``gen_args_<i>``;
* ``build_results_dict`` — the results dict before the tracker adds task hashes and the
  general config (evaluator_utils + simple_evaluate).
"""

import json

from lm_eval.loggers.utils import add_env_info, add_tokenizer_info, get_git_commit_hash
from lm_eval.utils import handle_non_serializable, hash_string


def make_sample_record(
    doc_id: int,
    doc: dict,
    target: str,
    prompt: str,
    gen_kwargs: dict,
    resp: str,
    metadata: dict,
    metric_name: str,
    filter_key: str = "none",
) -> dict:
    """One logged sample, keys in the evaluator's order.

    ``resp`` is the post-processed generation (think-stripped for thinking runs) — it becomes
    both resps[0][0] and filtered_resps[0] (no extraction filter on judged multi-turn tasks;
    filter name "none" like any lm-eval task without a filter pipeline).
    ``gen_kwargs`` is the task-defaults-updated-by-CLI dict, recorded verbatim as arg_1
    (i.e. pre-modify_gen_kwargs, exactly what lm-eval records from Instance.args).
    ``metadata`` None (log_completion_metadata off) leaves generation_metadata out, as the
    evaluator does when no request carries any.
    The trailing ``<metric_name>: 0.0`` is the placeholder the judge overwrites at scoring
    time (judge_vllm writes acc,none into results_*.json; per-sample placeholder mirrors
    lm-eval's example.update(metrics)).
    """
    record = {
        "doc_id": doc_id,
        "doc": doc,
        "target": target,
        "arguments": [(prompt, dict(gen_kwargs))],
        "resps": [[resp]],
        "filtered_resps": [resp],
        "filter": filter_key,
        "metrics": [metric_name],
        "doc_hash": hash_string(
            json.dumps(doc, indent=2, default=handle_non_serializable, ensure_ascii=False)
        ),
        "prompt_hash": hash_string(prompt),
        "target_hash": hash_string(str(target)),
        "generation_metadata": [[metadata]],
        metric_name: 0.0,
    }
    if metadata is None:
        del record["generation_metadata"]
    return record


def build_results_dict(
    model,
    task_results: dict,
    task_configs: dict,
    task_versions: dict,
    higher_is_better: dict,
    n_samples: dict,
    config_block: dict,
    start_unix: float,
) -> dict:
    """The results dict as lm-eval's evaluator returns it, before EvaluationTracker adds the
    task hashes and the general config (model name, system instruction, chat template, time)."""
    results = {
        "results": task_results,
        "group_subtasks": {t: [] for t in task_results},
        "configs": task_configs,
        "versions": task_versions,
        "n-shot": {t: 0 for t in task_results},
        "higher_is_better": higher_is_better,
        "n-samples": n_samples,
        "config": config_block,
        "git_hash": get_git_commit_hash(),
        "date": start_unix,
    }
    add_env_info(results)
    add_tokenizer_info(results, model)
    return results
