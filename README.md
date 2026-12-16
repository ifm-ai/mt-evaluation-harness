# mt-evaluation-harness (`mt_eval`)

Generation engine for multi-turn benchmarks, alongside `lm-evaluation-harness`. Generation stage
only: the CLI mirrors lm-eval's flags and the output files are byte-compatible with the fork, so
`judge_vllm.py`, `merge_results.py`, `eval_status.py` and the dashboard read them unchanged.
`configs.TASK_TO_HARNESS` routes tasks here.

Judged tasks are scored by `judge_vllm.py` through `judge_registry`. Programmatic tasks score
themselves in-task and write the metric into `results_*.json`, as lm-eval's `ifeval` does.

## Install

Editable install into every venv that can run a generation job, the same set `lm_eval` uses.
Without it, jobs fail with `mt-eval: command not found`.

```bash
<venv>/bin/pip install -e <repo>/mt-evaluation-harness --no-deps
```

`--no-deps` matters: these venvs carry patched vLLM builds that dependency resolution can replace.
`pyproject.toml` declares no hard runtime dependencies and imports `transformers`/`vllm` lazily.
mt_eval does require the lm-evaluation-harness fork (`lm_eval`), already installed in every eval
venv: it reuses the fork's argument parsing, stop handling and post-processing, and writes its
files with the fork's `EvaluationTracker`.

The editable finder pins one absolute path regardless of where you launch from, so install from
the shared checkout. To run another copy:

```bash
PYTHONPATH=<your-copy>/mt-evaluation-harness python -m mt_eval --model vllm …
```

## Usage

Benchmark data is read from the current directory, one subdirectory per benchmark:
`MultiChallenge/`, `MT_Bench/`, `aragen/`. `multi_if` and `mt_bench_arabic` load from Hugging
Face instead, at a pinned commit. `eval.py` runs
mt-eval from its `--benchmark-path` (default `<gen-eval-arabic>/local_benchmarks`), for
local and sbatch runs alike. For a direct `mt-eval` call, run it from that directory or pass
`--benchmark_path`.

`eval.py --sbatch` builds the whole job wrap (env, venv, results dir, harness command); there is
no runner script here.

```bash
python eval.py --sbatch --think google/gemma-4-E4B-it \
    --tasks mt_bench mt_bench_arabic multichallenge \
    --results-path /jais3/eval/results_optimized
```

`--limit 3` smokes it. Mixed task lists are fine: `create_eval_cmd` emits one command per harness.
To drive the CLI directly:

```bash
mt-eval --model vllm --apply_chat_template --log_samples --trust_remote_code \
  --model_args '{"pretrained": "google/gemma-4-E4B-it", "dtype": "bfloat16", "seed": 42,
                 "gpu_memory_utilization": 0.9, "tensor_parallel_size": 1,
                 "max_model_len": 32768, "log_completion_metadata": true,
                 "enable_thinking": true,
                 "think_end_token": "</think>|</think_fast>|</think_faster>|<channel\\|>|</ifm\\|think>"}' \
  --gen_kwargs 'temperature=1.0,do_sample=True,top_p=0.95,top_k=64,max_gen_toks=32768' \
  --tasks mt_bench,multichallenge \
  --output_path <model_dir>/results.json
```

`--model_args` takes the JSON `helpers.get_model_args` produces, or lm-eval csv `k=v`.
Model args read by mt-eval, with the fork's `vllm` names, defaults and checks: `pretrained`,
`max_model_len` (`-1`: the engine picks the window), `enable_thinking` (requires
`think_end_token`), `chat_template_args` (`{"reasoning_effort": "low"|"high"}` for
jais-3/xllm), `think_end_token`, `log_completion_metadata`, `max_gen_toks`, `truncation_side`
(`none`|`left`|`right`|`middle`), `min_gen_toks`, `trust_remote_code`; everything else goes to
`vllm.LLM`.
`helpers.get_ckpt_venv` is the source of truth for the venv. In `think_end_token`, note the
doubled backslashes: inside JSON a lone `\|` is an invalid escape.

Judge and merge as usual afterwards.

### Dummy engine (CPU, no vLLM)

`--model dummy` swaps only the vLLM engine for `mt_eval/models/dummy.py`: the real tokenizer and chat
template still build every prompt, so the files have the same layout as a real run. The dummy
answers `dummy reasoning <n>` + the template's closing tag + `dummy answer <n>` when the prompt
thinks, `dummy answer <n>` otherwise, and cuts at `max_gen_toks` (`finish_reason: length`).
All six tasks run in about 10 s:

```bash
mt-eval --model dummy --apply_chat_template --log_samples \
  --model_args '{"pretrained": "inception42/Jais-3-0.9B", "trust_remote_code": true,
                 "chat_template_args": {"reasoning_effort": "low"}}' \
  --tasks mt_bench,multichallenge --output_path /tmp/dummy/results.json
```

Without `--model_args` (the command eval.py's `--dummy` builds) the dummy uses lm-eval's own
dummy tokenizer (`lm_eval.models.dummy.DummyLM.tokenizer_name`).

### Context budget

A turn's answer becomes the next turn's prompt, so `helpers.resolve_multiturn_budget` sizes the
window to `per_turn × configs.TASK_NUM_TURNS[task]` and caps `max_gen_toks` at `per_turn`. Both
halves are required: with `max_gen_toks` equal to the window, a runaway turn-1 trace fills it and
later turns get about 1 token. If the model's config length or `--max-model-length` caps the
window, `per_turn` is divided instead. Single-turn tasks are unaffected.

## Layout

```
mt_eval/
  __main__.py      lm-eval-compatible CLI (python -m mt_eval): parse, build the model, save
  evaluator.py     run tasks -> results dict + sample records (like lm_eval.evaluator)
  io.py            sample records + results dict, written by lm_eval's EvaluationTracker
  models/          laid out like lm_eval.models
    multiturn.py   MultiTurnLM: engine (vLLM or dummy) + tokenizer, chat template, stop
                   handling, context fitting, completion metadata
    dummy.py       DummyLLM: CPU stand-in for vllm.LLM (--model dummy)
    thinking.py    ThinkingFormat (read from the template), trace/answer split, history messages
  tasks/           registry + base Task; one directory per benchmark, importing it registers it
pyproject.toml   packaging + the mt-eval console script
tests/           pytest suite; tests/testdata holds the fixtures
```

## Thinking and grading policy

What a thinking generation contributes to history versus to judging. History is
`mt_eval/models/thinking.py`; grading is `judge_registry/utils.py` in the parent repo.

### Reading the format from the template

Templates disagree on how an earlier assistant turn carries reasoning: Qwen and K2-Think drop it,
ifm (Jais-3, K2-Horizon) and K2-V2 render it, and each reads a different message field
(`reasoning_content`, `think`, `think_fast`, `think_faster`, `reasoning`). No tag list is
hardcoded. `ThinkingFormat` renders a final assistant turn `{content: ANSWER, <field>: TRACE}` for
every field the template mentions, and keeps the fields whose trace is rendered before the answer.
From that render it reads:

- `field`: the message key that carries the trace. If several fit, the one whose opening tag
  ends the generation prompt wins, so the field follows the effort the prompt opened
  (`<ifm|think_faster>` at low effort selects `think_faster`).
- `opener`: the tag the generation prompt ends with when it opens thinking (Qwen3.5
  `<think>\n`); `None` when the model opens it itself (Qwen3) or the prompt closes it.
- `closer`: the closing tag the template uses.

Fallback, used only when the template renders no trace at all (Olmo-3): if the prompt ends with
`<X>` and `think_end_token` matches `</X>`, `<X>` is the opener. A warning is printed if
`think_end_token` does not match the closer the template uses.

### Generation: the fork's own rules

Everything a single generation shares with an lm-eval `vllm` run is the fork's code, not a
copy: `MultiTurnLM` borrows the fork's `VLLM` methods (`_FORK_METHODS` in
`models/multiturn.py`). Both harnesses therefore resolve gen kwargs, fit each prompt into the
window (`max_model_len`, `truncation_side`, `min_gen_toks`), split a completion at the last
`think_end_token` match and write the same completion metadata, including `truncated`,
`token_count_method` and the per-request window plan (`prompt_token_count`,
`prompt_truncated`, `max_gen_toks`, ...). With thinking on, only eos stops the engine; task
stops are cut from the answer afterwards. Without vLLM installed (CPU, `--model dummy`) the
fork's module is imported against placeholder `vllm` modules that are removed right after.

The split, as the fork does it: a closing tag splits trace and answer; no closing tag and
`finish_reason == "length"` is an unfinished trace (`truncated`, empty answer); no closing tag
and a normal stop is a direct answer.

### History rule

Every earlier assistant turn goes through the template as `{content: answer, <field>: trace}`.
The template decides whether the trace is shown, hidden, or wrapped, so a turn is rendered
exactly as the model was trained to see it. Scripted turns (multichallenge, aragen gold answers)
are passed unchanged.

1. Closing tag present: split into trace + answer. Trace to the thinking field, answer to
   content.
2. *(parent)* Grade the answer only, not the trace or tags.
3. *(parent)* No answer extractable: judge the reasoning instead, truncated to its last
   `REASONING_TAIL_NUM_CHARS_TO_KEEP` characters. Judging only; the trace stays out of content.
4. Unfinished reasoning goes to the thinking field with empty content:
   `{"content": "", <field>: raw}`. Unfinished means the fork marked it `truncated`, or it
   stopped without a closing tag although the prompt opened thinking: the model ended inside
   its trace. That second case is the one history-only rule (`unfinished_trace`); the fork
   calls it a direct answer, which only changes `metadata.reasoning`, not `resps`.
5. No closing tag and thinking was not open (low effort closes it in the prompt, or
   `enable_thinking=False`): the completion is a direct answer and goes to content.
6. Judge input and history are independent:

   | | judge input | history content | history thinking |
   |---|---|---|---|
   | completed response | final answer | final answer | completed trace |
   | unfinished reasoning | raw trace | *(empty)* | raw trace |
   | direct answer | completion | completion | *(empty)* |

`configs.THINKING_CLOSING_TAGS` in the parent misses `</ifm|think_fast>`; `ThinkingFormat` warns
when `think_end_token` does not cover the template's closer.

In-task scoring reuses lm-eval's IFEval checkers, which call `langdetect.detect()`. That samples,
so scores are not bit-reproducible: ~0.3% of records flip between identical runs, moving the
headline in the 4th decimal. Rankings are unaffected. Same for `ifeval` / `ifeval_ar`.

## Tests

`pytest`, laid out like `lm-evaluation-harness/tests/`, CPU only. Marked tiers skip themselves
when what they need is absent; tiers overlap (305 tests in total).

| selector | n | needs |
|---|---|---|
| *(no marker)* | 60 | nothing |
| `-m needs_benchmarks` | 54 | benchmark files under `$MT_EVAL_BENCHMARK_PATH` (default `<gen-eval-arabic>/local_benchmarks`) |
| `-m needs_pipeline` | 197 | the parent repo importable (`configs`) |
| `-m needs_gold` | 37 | the gold samples under `MT_EVAL_GOLD_DIR` |
| `-m needs_judge` | 3 | an importable `judge_registry` (torch, vllm) |

Gold labels: `MT_EVAL_GOLD_DIR` defaults to the Qwen3.5-4B thinking-high run. `test_gold.py`
replays its completions through every task (`tests/gold.py::ReplayLLM`, a `DummyLLM` that answers
with the recorded completion) and requires every prompt and record to match the gold files. The
gold run predates the fork's newer metadata, so records may only differ by the keys the fork
adds (`FORK_ADDED_KEYS`) and by the fork's no-close-tag rule on `metadata.reasoning` (multi_if
docs 560 and 1025); `resps` and prompts are exact.

| file | covers |
|---|---|
| `test_gold.py` | every task reproduces the gold prompts and records |
| `test_thinking.py` | `ThinkingFormat` per template family, the history rules |
| `test_generation.py` | the fork's borrowed members; window, truncation, `min_gen_toks`, `-1`, stops |
| `test_pipeline.py` | every command eval.py builds for mt-eval tasks (and its `--dummy` one), run on the dummy |
| `test_dummy.py` | full CLI runs on the dummy engine: counts, record layout, history, cut turns |
| `test_tasks.py` | task flows over real benchmark data |
| `test_output_faithfulness.py` | record schema against a vendored fork sample |
| `test_multi_if_scoring.py` | in-task IFEval arithmetic from recorded checker outputs |

Templates are read from the HF cache (`HF_HOME`, `HF_HUB_OFFLINE=1`); a model missing from the
cache is skipped. A working env: python 3.12 with this package, the fork
(`../lm-evaluation-harness`), `transformers`, `datasets`, `langdetect`, `immutabledict`, `nltk`,
`pytest` (no torch or vllm needed).

`conftest.py` owns markers, skip reasons and fixtures, and puts this checkout ahead of the
installed `mt_eval` on `sys.path`.

## Adding a task

1. Stage the data in its own subdirectory of the benchmarks directory.
2. Create `mt_eval/tasks/<name>/` with `task.py` and an `__init__.py` holding
   `from . import task`.
3. In `task.py`: subclass `Task`, set `NAME` (becomes the samples filename and results key) and
   `METRIC`, implement `load_docs()` and `run(model, cli_gen_kwargs)`, decorate with `@register`.
   `run()` drives `model.generate_batch(...)` and returns `self.record(...)` rows.
4. Build history with `ThinkingHistory`, never by hand: `from_generation(gen)` for a turn you
   generated, `message(m)` for a scripted one. Call it before mutating the generation.
5. Import the package at the bottom of `tasks/__init__.py`.
6. In the parent `configs.py`: `TASK_TO_HARNESS`, `TASK_MAX_MODEL_LEN`, `EN_TASKS`/`AR_TASKS`, and
   `TASK_NUM_TURNS` if it chains turns.
7. Scoring: either a `judge_registry` entry matching `NAME` with `METRIC` left as a placeholder, or
   in-task scoring returning real numbers from `results_entry()`, checkers kept in the task
   directory.
8. Add its flow to `test_tasks.py`, and to `test_thinking_history_templates.py` if it introduces a
   new history shape.
9. Smoke with `--limit 2` and check `finish_reason` for truncation.

Variants of one benchmark share the directory and a base class, differing only in `NAME` and the
data file.
