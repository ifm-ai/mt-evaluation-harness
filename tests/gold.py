"""Replay a gold run through the real task code, then diff our records against it.

The gold run is a real Qwen3.5-4B thinking run of every multi-turn task (see
conftest.GOLD_DIR). A replay engine stands in for vLLM: given a prompt the task code built,
it returns the completion the gold run produced for that same prompt. Turn 1 therefore
replays the gold answer, which makes our turn-2 prompt comparable byte for byte with the
gold turn-2 prompt — the whole multi-turn path is checked without a GPU.

A prompt the gold run never saw is a mismatch (it is recorded and answered with a
placeholder), except aragen Round 2's follow-up turn, whose prompt the gold samples do not
store: it replays doc.model_answer_2 in row order and is reported as unverifiable.

Test-only code: mt_eval itself never compares against gold.
"""

import json
from pathlib import Path
from types import SimpleNamespace

from mt_eval.models.dummy import DummyLLM

GOLD_TASKS = (
    "multichallenge",
    "mt_bench",
    "mt_bench_arabic",
    "multi_if",
    "aragen_12_24",
    "aragen_03_25",
)

# Metadata recomputed from re-encoded text, not from vLLM's own token ids: reported, not
# asserted (see compare_records).
TOKEN_COUNT_KEYS = ("generated_token_count", "reasoning_token_count", "answer_token_count")
# Multi-IF's IFEval checkers are nondeterministic (langdetect samples), so values may flip.
NONDETERMINISTIC_KEYS = ("multi_if_accuracy", "multi_if_score")
PLACEHOLDER = "<<no gold completion for this prompt>>"
# Metadata the fork's VLLM writes and the gold run (an older mt_eval) did not: the truncated
# flag and count method of its completion split, and the per-request window plan.
FORK_ADDED_KEYS = (
    "truncated",
    "token_count_method",
    "max_model_len",
    "prompt_token_count",
    "original_prompt_token_count",
    "prompt_truncated",
    "prompt_truncation_side",
    "requested_max_gen_toks",
    "max_gen_toks",
)


def expected_metadata(gold_meta: dict) -> dict:
    """Gold metadata under the fork's completion rule, which differs from the gold run's in
    one case: no closing tag and a normal stop is a direct answer, not reasoning — so
    reasoning is empty and every word counts as answer (resps is unchanged)."""
    if gold_meta.get("has_think_end_token") is False and gold_meta["finish_reason"] != "length":
        return gold_meta | {
            "reasoning": "",
            "reasoning_word_count": 0,
            "answer_word_count": gold_meta["word_count"],
        }
    return gold_meta


def load_gold(gold_dir: Path):
    """({task: records}, run config) for the latest gold samples file of each task."""
    records = {}
    for task in GOLD_TASKS:
        files = sorted(gold_dir.glob(f"samples_{task}_2026*.jsonl"))
        if files:
            with open(files[-1], encoding="utf-8") as fin:
                records[task] = [json.loads(line) for line in fin if line.strip()]
    results = sorted(gold_dir.glob("results_*.json"))
    config = json.loads(results[-1].read_text(encoding="utf-8"))["config"]
    return records, config


def raw_completion(record) -> str:
    """The raw generation a gold record came from: trace + matched closing tag + answer.

    The answer was left-stripped when it was split off, so the whitespace the model wrote
    after the tag is lost; Qwen writes "\\n\\n", which keeps word_count faithful.
    """
    metadata = record["generation_metadata"][0][0]
    if metadata.get("matched_think_end_token"):
        return (
            metadata["reasoning"]
            + metadata["matched_think_end_token"]
            + "\n\n"
            + record["resps"][0][0]
        )
    # no closing tag: the whole generation is the (unfinished) trace
    return metadata.get("reasoning") or record["resps"][0][0]


class ReplayLLM(DummyLLM):
    """The dummy engine, answering each prompt with the gold run's completion for it."""

    def __init__(self, model, gold_records):
        super().__init__(model)
        self.completions = {}  # prompt token ids -> [(text, finish, stop), ...] in doc order
        self.follow_ups = []  # aragen Round 2 turn-2 answers, in row order
        for record in gold_records:
            key = tuple(model.tok_encode(record["arguments"]["gen_args_0"]["arg_0"]))
            metadata = record["generation_metadata"][0][0]
            self.completions.setdefault(key, []).append(
                (raw_completion(record), metadata["finish_reason"], metadata["stop_reason"])
            )
            if record["doc"].get("Round") == 2:
                # its prompt is not stored; replay the answer behind an empty trace
                self.follow_ups.append(
                    ("</think>" + (record["doc"].get("model_answer_2") or ""), "stop", None)
                )
        self.misses, self.unverifiable = [], 0

    def generate(self, inputs, sampling_params):
        outputs = []
        for request, params in zip(inputs, sampling_params):
            queue = self.completions.get(tuple(request["prompt_token_ids"]))
            if queue:
                completion = queue.pop(0)
            elif self.follow_ups:
                completion = self.follow_ups.pop(0)
                self.unverifiable += 1
            else:
                self.misses.append(self.model.tokenizer.decode(request["prompt_token_ids"]))
                completion = (PLACEHOLDER, "stop", None)
            # replayed verbatim: the gold run already applied its own token limit
            text, finish_reason, stop_reason = completion
            outputs.append(
                SimpleNamespace(outputs=[self.complete(text, None, finish_reason, stop_reason)])
            )
        return outputs


def first_difference(ours: str, gold: str, context: int = 80) -> str:
    index = next(
        (i for i, (a, b) in enumerate(zip(ours, gold)) if a != b), min(len(ours), len(gold))
    )
    return (
        f"at char {index}: ours={ours[max(0, index - context):index + context]!r} "
        f"gold={gold[max(0, index - context):index + context]!r}"
    )


def compare_records(ours: list, gold: list) -> dict:
    """{field: [doc_id, ...]} for every record field that differs from gold.

    Our metadata is the gold metadata with the fork's FORK_ADDED_KEYS inserted, under the
    fork's completion rule (expected_metadata).
    Token counts are recomputed from re-encoded text here, so they are only counted (under
    "token_counts (not asserted)"); the multi_if metric values are nondeterministic and skipped.
    """
    diffs = {}

    def add(field, doc_id):
        diffs.setdefault(field, []).append(doc_id)

    if len(ours) != len(gold):
        add("record_count", f"ours={len(ours)} gold={len(gold)}")
    for mine, theirs in zip(ours, gold):
        doc_id = theirs["doc_id"]
        if list(mine) != list(theirs):
            add("record_keys", doc_id)
        for field in theirs:
            if field in ("generation_metadata", *NONDETERMINISTIC_KEYS):
                continue
            if mine.get(field) != theirs[field]:
                add(field, doc_id)
        my_meta = mine["generation_metadata"][0][0]
        gold_meta = expected_metadata(theirs["generation_metadata"][0][0])
        if [k for k in my_meta if k not in FORK_ADDED_KEYS] != list(gold_meta):
            add("metadata_keys", doc_id)
        for key, value in gold_meta.items():
            if my_meta.get(key) != value:
                add(
                    "token_counts (not asserted)" if key in TOKEN_COUNT_KEYS else f"metadata.{key}",
                    doc_id,
                )
    return diffs


def asserted(diffs: dict) -> dict:
    return {k: v for k, v in diffs.items() if not k.endswith("(not asserted)")}
