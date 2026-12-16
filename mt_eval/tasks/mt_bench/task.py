"""MT-Bench (FastChat llm_judge) — self-conditioned 2-turn task, English + Arabic.

80 questions x 2 user turns. Faithful FastChat flow: generate turn 1 from [user q1]; then
generate turn 2 from [user q1, assistant answer1, user q2] where answer1 is the model's OWN
turn-1 answer — self-conditioned, which is exactly what lm-eval cannot do and why this
harness exists. answer1 goes into the turn-2 history with its trace in the template's thinking
field (thinking.ThinkingHistory); the template decides whether the model sees the trace.

Each question emits TWO sample records (turn 1, turn 2) with sequential doc_ids
(2*i, 2*i+1). The doc carries everything a judge prompt needs to pick the FastChat
single-v1 / single-math-v1 / multi-turn prompt variant and rebuild the conversation:
question_id, category, turn (1|2), turns (both user prompts), reference (gpt-4 reference
turns, present for the NEED_REF_CATS categories), and prev_answer (turn-2 rows: the
model's turn-1 answer). target = the reference turn text when available else "" (the
1-10 judge grades against the reference, not an exact target).

MT-Bench-Arabic is the same task over the QCRI/mt-bench-ar Hugging Face Space (same file
layout), with 11 typos in the questions corrected (see TYPO_FIXES).
"""

from pathlib import Path

from huggingface_hub import hf_hub_download

from .. import Task, read_jsonl, register
from ...models.thinking import ThinkingHistory


class MTBenchBase(Task):
    METRIC = "judge_score_placeholder"
    BENCH_DIR = None  # subdir under the benchmark path, FastChat file layout

    def data_file(self, name: str) -> Path:
        return self.benchmark_path / self.BENCH_DIR / name

    def load_docs(self) -> list:
        questions = sorted(
            read_jsonl(self.data_file("question.jsonl")), key=lambda q: q["question_id"]
        )
        references = {}
        ref_file = self.data_file("reference_answer/gpt-4.jsonl")
        if ref_file.exists():
            for row in read_jsonl(ref_file):
                references[row["question_id"]] = row["choices"][0]["turns"]
        for question in questions:
            question["reference"] = references.get(question["question_id"])
        return questions[: self.limit] if self.limit else questions

    def run(self, model, cli_gen_kwargs: dict) -> list:
        questions = self.docs()
        gen_kwargs = self.merged_gen_kwargs(cli_gen_kwargs)
        print(
            f"[mt_eval] {self.NAME}: {len(questions)} questions x 2 self-conditioned turns",
            flush=True,
        )

        turn1_convs = [
            [{"role": "user", "content": q["turns"][0]}] for q in questions
        ]
        turn1_gens = model.generate_batch(turn1_convs, gen_kwargs, task=f"{self.NAME} turn 1")

        # Turn-2 history carries the model's OWN turn-1 output: the answer as content, the
        # trace in the template's thinking field, if it has one.
        history = ThinkingHistory(model)
        turn2_convs = [
            [
                {"role": "user", "content": q["turns"][0]},
                history.from_generation(g1),
                {"role": "user", "content": q["turns"][1]},
            ]
            for q, g1 in zip(questions, turn1_gens)
        ]
        turn2_gens = model.generate_batch(turn2_convs, gen_kwargs, task=f"{self.NAME} turn 2")

        samples = []
        for i, (q, g1, g2) in enumerate(zip(questions, turn1_gens, turn2_gens)):
            base_doc = {
                "question_id": q["question_id"],
                "category": q["category"],
                "turns": q["turns"],
                "reference": q["reference"],
            }
            reference = q["reference"] or ["", ""]
            samples.append(
                self.record(
                    doc_id=2 * i,
                    doc={**base_doc, "turn": 1},
                    target=reference[0],
                    generation=g1,
                    gen_kwargs=gen_kwargs,
                )
            )
            samples.append(
                self.record(
                    doc_id=2 * i + 1,
                    doc={**base_doc, "turn": 2, "prev_answer": g1.text},
                    target=reference[1],
                    generation=g2,
                    gen_kwargs=gen_kwargs,
                )
            )
        return samples

    def task_config(self) -> dict:
        config = super().task_config()
        config.update(
            {
                "dataset_path": "json",
                "dataset_kwargs": {
                    "data_files": {"test": f"{self.BENCH_DIR}/question.jsonl"}
                },
                "test_split": "test",
            }
        )
        return config


@register
class MTBench(MTBenchBase):
    NAME = "mt_bench"
    BENCH_DIR = "MT_Bench"


@register
class MTBenchArabic(MTBenchBase):
    NAME = "mt_bench_arabic"
    # Read with hf_hub_download (not `datasets`) so offline runs (HF_HUB_OFFLINE=1) find the
    # cached files by their pinned commit. The repo is a Space, not a dataset.
    REPO = "QCRI/mt-bench-ar"
    REVISION = "26f3a6bcbadd03373d4232add992d5803c7af558"  # HF commit, pinned 2026-12-16
    BENCH_DIR = "data/mt_bench_ar"  # subdir in the Space
    # (question_id, turn) -> (text in the Space, corrected text). Earlier results were generated
    # with these corrections, so keeping them keeps the prompts identical.
    TYPO_FIXES = {
        (90, 2): ("تستخدام", "تستخدم"),
        (122, 1): ("[اكتب", "اكتب"),
        (123, 1): ("[اكتب", "اكتب"),
        (124, 2): ("؟?", "؟"),
        (126, 1): ("التخرين", "التخزين"),
        (127, 1): ("أعدلد", "أعداد"),
        (129, 1): ("مصقوفتين", "مصفوفتين"),
        (130, 1): ("مصقوفتين", "مصفوفتين"),
        (132, 1): ("يإحدى", "بإحدى"),
        (135, 2): ("اقترج", "اقترح"),
        (139, 2): ("'b' و '' و 'c'", "'b' و 'c'"),
    }

    def data_file(self, name: str) -> Path:
        return Path(
            hf_hub_download(
                self.REPO, f"{self.BENCH_DIR}/{name}", repo_type="space", revision=self.REVISION
            )
        )

    def load_docs(self) -> list:
        questions = super().load_docs()
        for question in questions:
            for i, text in enumerate(question["turns"]):
                fix = self.TYPO_FIXES.get((question["question_id"], i + 1))
                if fix:
                    if text.count(fix[0]) != 1:
                        raise ValueError(f"typo fix for question {question['question_id']} does not apply")
                    question["turns"][i] = text.replace(*fix)
        return questions

    def task_config(self) -> dict:
        config = super().task_config()
        config.update(
            {
                "dataset_path": f"spaces/{self.REPO}",
                "dataset_kwargs": {
                    "revision": self.REVISION,
                    "data_files": {"test": f"{self.BENCH_DIR}/question.jsonl"},
                },
            }
        )
        return config
