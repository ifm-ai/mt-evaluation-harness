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


class ReplayLLM:
    """The surface of vllm.LLM that MultiTurnLM uses, answering from the gold run."""

    def __init__(self, tokenizer, gold_records, max_model_len):
        self.tokenizer = tokenizer
        self.llm_engine = SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=max_model_len)
        )
        self.completions = {}  # prompt token ids -> [completion, ...] in doc order
        self.follow_ups = []  # aragen Round 2 turn-2 answers, in row order
        for record in gold_records:
            key = tuple(self._encode(record["arguments"]["gen_args_0"]["arg_0"]))
            self.completions.setdefault(key, []).append(self._completion(record))
            if record["doc"].get("Round") == 2:
                # its prompt is not stored; replay the answer behind an empty trace
                self.follow_ups.append(
                    self._make("</think>" + (record["doc"].get("model_answer_2") or ""))
                )
        self.misses, self.unverifiable = [], 0

    def _encode(self, text):
        return self.tokenizer(text, add_special_tokens=False).input_ids

    def _make(self, text, finish_reason="stop", stop_reason=None):
        return SimpleNamespace(
            text=text,
            token_ids=self._encode(text),
            finish_reason=finish_reason,
            stop_reason=stop_reason,
        )

    def _completion(self, record):
        metadata = record["generation_metadata"][0][0]
        return self._make(
            raw_completion(record), metadata["finish_reason"], metadata["stop_reason"]
        )

    def generate(self, inputs, sampling_params):
        outputs = []
        for request in inputs:
            queue = self.completions.get(tuple(request["prompt_token_ids"]))
            if queue:
                completion = queue.pop(0)
            elif self.follow_ups:
                completion = self.follow_ups.pop(0)
                self.unverifiable += 1
            else:
                prompt = self.tokenizer.decode(request["prompt_token_ids"])
                self.misses.append(prompt)
                completion = self._make(PLACEHOLDER)
            outputs.append(SimpleNamespace(outputs=[completion]))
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
        gold_meta = theirs["generation_metadata"][0][0]
        if list(my_meta) != list(gold_meta):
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
