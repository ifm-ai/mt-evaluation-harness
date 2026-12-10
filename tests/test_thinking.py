"""Thinking format and multi-turn history, against the real chat templates.

Part 1 checks what ThinkingFormat reads from each template (no tag or field is hard-coded in
mt_eval, so this table is the contract). Part 2 renders every history case through the real
template — scripted turns (C), our own completed turn (D1), a direct answer (D2) and a trace
that never closed (D3) — for every template and pipeline configuration. Part 3 unit-tests the
trace/answer split rules with no tokenizer.

CPU only: tokenizers come from the HF cache; a template that is not cached is skipped.
"""

from types import SimpleNamespace

import pytest

from mt_eval.models.multiturn import Generation, postprocess_response_text
from mt_eval.models.thinking import ThinkingHistory, missing_close_trace, split_trace

from .conftest import PIPELINE, TEMPLATE_MODELS, build_model

# the pipeline's think_end_token (configs.THINKING_CLOSING_TAGS), read from the parent repo
try:
    import sys

    sys.path.insert(0, str(PIPELINE))
    from configs import THINKING_CLOSING_TAGS
except ImportError:  # pragma: no cover - outside the pipeline repo
    THINKING_CLOSING_TAGS = None

# how helpers.get_model_args configures each kind of run
CONFIGS = {
    "think": dict(
        enable_thinking=True,
        chat_template_args={"reasoning_effort": "high"},
        think_end_token=THINKING_CLOSING_TAGS,
    ),
    # jais-3 / k2-horizon instruct runs: thinking on at low effort
    "think_low": dict(
        enable_thinking=True,
        chat_template_args={"reasoning_effort": "low"},
        think_end_token=THINKING_CLOSING_TAGS,
    ),
    "instruct": dict(enable_thinking=False),
}

QWEN = ("reasoning_content", "<think>", "</think>")
QWEN_NO_OPENER = ("reasoning_content", None, "</think>")
IFM_HIGH = ("think", "<ifm|think>", "</ifm|think>")
IFM_LOW = ("think_faster", "<ifm|think_faster>", "</ifm|think_faster>")
K2_HIGH = ("think", "<think>", "</think>")
K2_LOW = ("think_faster", "<think_faster>", "</think_faster>")
GEMMA = ("reasoning", None, "<channel|>")

# (field, opener, closer) the template defines, per configuration
EXPECTED_FORMATS = {
    "Qwen/Qwen3.5-4B": {"think": QWEN, "think_low": QWEN, "instruct": QWEN_NO_OPENER},
    "Qwen/Qwen3-4B": dict.fromkeys(CONFIGS, QWEN_NO_OPENER),
    "inception42/Jais-3-0.9B": {"think": IFM_HIGH, "think_low": IFM_LOW, "instruct": IFM_HIGH},
    "IFM/K2-Horizon-7B": {"think": IFM_HIGH, "think_low": IFM_LOW, "instruct": IFM_HIGH},
    "LLM360/K2-Think-V2": {"think": K2_HIGH, "think_low": K2_LOW, "instruct": K2_HIGH},
    "LLM360/K2-V2-Instruct": {
        "think": K2_HIGH,
        "think_low": K2_LOW,
        "instruct": ("think_fast", "<think_fast>", "</think_fast>"),
    },
    "allenai/Olmo-3-32B-Think": {
        "think": (None, "<think>", "</think>"),
        "think_low": (None, "<think>", "</think>"),
        "instruct": (None, None, None),
    },
    "google/gemma-4-E4B-it": dict.fromkeys(CONFIGS, GEMMA),
    "TheFinAI/Fin-o1-14B": dict.fromkeys(CONFIGS, QWEN_NO_OPENER),
}

_MODELS = {}


def model_for(name, config):
    if (name, config) not in _MODELS:
        try:
            _MODELS[(name, config)] = build_model(pretrained=name, **CONFIGS[config])
        except OSError as error:  # not in the HF cache
            pytest.skip(f"{name} is not available offline: {error}")
    return _MODELS[(name, config)]


CELLS = [
    pytest.param(name, config, id=f"{name.split('/')[-1]}-{config}")
    for name in TEMPLATE_MODELS
    for config in CONFIGS
]


# ── part 1: the format each template defines ─────────────────────────────────────────

@pytest.mark.needs_pipeline
@pytest.mark.parametrize("name, config", CELLS)
def test_thinking_format_is_read_from_the_template(name, config):
    thinking = model_for(name, config).thinking
    assert (thinking.field, thinking.opener, thinking.closer) == EXPECTED_FORMATS[name][config]


@pytest.mark.needs_pipeline
@pytest.mark.parametrize("name, config", CELLS)
def test_prompt_opens_thinking_exactly_when_the_template_opens_it(name, config):
    model = model_for(name, config)
    prompt = model.apply_chat_template([{"role": "user", "content": "q"}])
    assert model.thinking.prompt_opens_thinking(prompt) == bool(model.thinking.opener)


# ── part 2: every history case, rendered by the real template ───────────────────────

def completed(model, trace, answer):
    """A generation that thought and answered, shaped like MultiTurnLM's output."""
    closer = model.thinking.closer or "</think>"
    return Generation(
        text=answer,
        raw=f"{trace}{closer}\n\n{answer}",
        prompt="",
        metadata={"reasoning": trace, "matched_think_end_token": closer},
    )


def history_segment(model, assistant_message):
    """The rendered text between the turn-1 user message and the turn-2 user message."""
    prompt = model.apply_chat_template(
        [
            {"role": "user", "content": "QUESTION_ONE"},
            assistant_message,
            {"role": "user", "content": "QUESTION_TWO"},
        ]
    )
    return prompt[prompt.index("QUESTION_ONE") + len("QUESTION_ONE"):prompt.index("QUESTION_TWO")]


def assert_trace_only_inside_its_block(model, segment, trace):
    """A trace is either dropped by the template or shown inside the template's own block —
    never as visible answer text, and never with stray closing tags."""
    if trace not in segment:
        return
    thinking = model.thinking
    assert thinking.closer, "a shown trace needs a closing tag"
    before, after = segment.split(trace, 1)
    # exactly one closing tag in the turn, and it follows the trace
    assert segment.count(thinking.closer) == 1 and thinking.closer in after, segment
    assert thinking.closer not in before, segment


@pytest.mark.needs_pipeline
@pytest.mark.parametrize("name, config", CELLS)
def test_scripted_turn_is_passed_unchanged(name, config):
    """C: a dataset-scripted assistant turn renders exactly as the template renders the plain
    message (it is never rewritten); templates that require a thinking field get an empty one."""
    model = model_for(name, config)
    scripted = {"role": "assistant", "content": " 1. scripted answer"}
    segment = history_segment(model, ThinkingHistory(model).message(scripted))
    assert "1. scripted answer" in segment
    try:
        plain = history_segment(model, scripted)
    except Exception:  # the template requires a thinking field (ifm / Jais-3)
        assert model.thinking.field
        return
    assert segment == plain


@pytest.mark.needs_pipeline
@pytest.mark.parametrize("name, config", CELLS)
def test_completed_turn_shows_answer_and_template_handles_trace(name, config):
    """D1: our own turn goes back as {content: answer, <field>: trace}."""
    model = model_for(name, config)
    message = ThinkingHistory(model).from_generation(completed(model, "TRACE_TEXT", "FINAL_ANSWER"))
    assert message["content"] == "FINAL_ANSWER"
    if model.thinking.field:
        assert message[model.thinking.field] == "TRACE_TEXT"
    segment = history_segment(model, message)
    assert "FINAL_ANSWER" in segment
    assert_trace_only_inside_its_block(model, segment, "TRACE_TEXT")


@pytest.mark.needs_pipeline
@pytest.mark.parametrize("name, config", CELLS)
def test_direct_answer_is_shown_as_the_answer(name, config):
    """D2: a turn with no thinking at all (thinking off, or closed by the template)."""
    model = model_for(name, config)
    prompt = model.apply_chat_template([{"role": "user", "content": "q"}])
    generation = Generation(text="DIRECT_ANSWER", raw="DIRECT_ANSWER", prompt=prompt, metadata={})
    if model.thinking.prompt_opens_thinking(prompt):
        pytest.skip("the prompt opens thinking: a completion without a close is unfinished (D3)")
    segment = history_segment(model, ThinkingHistory(model).from_generation(generation))
    assert "DIRECT_ANSWER" in segment


@pytest.mark.needs_pipeline
@pytest.mark.parametrize("name, config", CELLS)
def test_unfinished_trace_is_never_shown_as_an_answer(name, config):
    """D3: a trace that never closed has no answer; it may only appear inside its block."""
    model = model_for(name, config)
    generation = Generation(
        text="",
        raw="UNFINISHED_TRACE",
        prompt="",
        metadata={"has_think_end_token": False, "reasoning": "UNFINISHED_TRACE"},
    )
    message = ThinkingHistory(model).from_generation(generation)
    assert message["content"] == ""
    assert_trace_only_inside_its_block(model, history_segment(model, message), "UNFINISHED_TRACE")


@pytest.mark.needs_pipeline
@pytest.mark.parametrize("name, config", CELLS)
def test_three_generated_turns_render(name, config):
    """The multi_if flow: every earlier assistant turn is one of ours, three times over."""
    model = model_for(name, config)
    history = ThinkingHistory(model)
    conversation = []
    for turn in range(3):
        conversation.append({"role": "user", "content": f"question {turn}"})
        assert model.apply_chat_template(conversation)
        conversation.append(history.from_generation(completed(model, f"trace {turn}", f"answer {turn}")))
    assert [m["role"] for m in conversation] == ["user", "assistant"] * 3


# ── part 3: split rules, no tokenizer ───────────────────────────────────────────────

OPEN = SimpleNamespace(
    field="think",
    opener="<think>",
    closer="</think>",
    closing_pattern="</think>",
    prompt_opens_thinking=lambda prompt: (prompt or "").rstrip().endswith("<think>"),
)


def test_split_trace_separates_a_closed_trace():
    generation = Generation("ignored", "trace</think>\n\nFINAL", "", {})
    assert split_trace(generation, "</think>") == ("trace", "FINAL")


def test_split_trace_prefers_the_metadata_split():
    generation = Generation(
        "FINAL", "raw", "", {"reasoning": "trace", "matched_think_end_token": "</think>"}
    )
    assert split_trace(generation, "</think>") == ("trace", "FINAL")


def test_split_trace_reports_no_trace_for_a_direct_answer():
    assert split_trace(Generation("DIRECT", "DIRECT", "", {}), "</think>") == ("", "DIRECT")


def test_missing_close_from_metadata_is_unfinished():
    generation = Generation("", "trace", "", {"has_think_end_token": False, "reasoning": "trace"})
    assert missing_close_trace(generation, OPEN) == "trace"


def test_missing_close_after_an_open_prompt_is_unfinished():
    """No think_end_token (instruct run) but the prompt opened thinking: the metadata cannot
    tell, the prompt can."""
    assert missing_close_trace(Generation("trace", "trace", "<think>\n", {}), OPEN) == "trace"


def test_no_close_after_a_closed_prompt_is_a_direct_answer():
    generation = Generation("DIRECT", "DIRECT", "<think>\n</think>\n", {})
    assert missing_close_trace(generation, OPEN) is None


def test_a_closed_trace_is_not_unfinished():
    assert missing_close_trace(Generation("FINAL", "trace</think>FINAL", "<think>\n", {}), OPEN) is None


@pytest.mark.parametrize(
    "raw, prompt, think_end_token, expected",
    [
        ("trace</think>FINAL", "<think>\n", None, "FINAL"),
        ("unfinished trace", "<think>\n", None, "unfinished trace"),
        ("Explain </think> literally", "<think>\n</think>\n", None, "Explain </think> literally"),
        ("FINAL", "<think>\n", "</think>", "FINAL"),
    ],
    ids=["open-prompt-split", "open-prompt-unfinished", "closed-prompt-untouched", "already-split"],
)
def test_postprocess_splits_only_when_the_prompt_left_thinking_open(
    raw, prompt, think_end_token, expected
):
    assert postprocess_response_text(raw, prompt, [], think_end_token, OPEN) == expected
