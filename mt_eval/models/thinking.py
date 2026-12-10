"""Thinking, as the model's own chat template formats it, and the history built from it.

Templates disagree on how a reasoning trace is shown, and only the template knows:

* which message field carries an assistant turn's trace (`reasoning_content` for Qwen,
  `think` / `think_fast` / `think_faster` for K2 and the ifm/Jais-3 family, `reasoning` for
  gemma-4, none for Olmo), and whether earlier turns show it at all (Qwen and K2 drop it, ifm
  shows it);
* which tag the generation prompt opens thinking with (`<think>`, `<ifm|think_faster>`, ...),
  if it opens one, and which tag closes it.

`ThinkingFormat` reads this from the template by rendering probe messages, so no tag or field
list is hard-coded. History then always sends an earlier assistant turn as
``{"content": answer, <field>: trace}`` and lets the template decide what the model sees.

Splitting a completion into trace and answer is not done here: the fork's own rule
(`think_end_token`, see models/multiturn.py) produces the answer and `metadata.reasoning`.
The one history-only decision is `unfinished_trace`.

Fallback, used only when the template never renders a trace: `think_end_token` confirms a tag
the prompt ends with as a thinking opener (Olmo opens `<think>` but has no reasoning field).
"""

import re

_TAG = re.compile(r"<[^<>\s]+>")
_QUESTION = "mt_eval_probe_question"
_TRACE = "mt_eval_probe_trace"
_ANSWER = "mt_eval_probe_answer"


def _message_fields(chat_template) -> list:
    """Message keys the template reads (message.x, message['x'], message.get('x')), in order."""
    source = chat_template if isinstance(chat_template, str) else str(chat_template)
    found = re.findall(
        r"message(?:\.get\(\s*['\"](\w+)['\"]|\[['\"](\w+)['\"]\]|\.(\w+))", source
    )
    fields = []
    for groups in found:
        name = next(g for g in groups if g)
        if name not in fields and name not in ("role", "content", "get"):
            fields.append(name)
    return fields


class ThinkingFormat:
    """How one model's template formats thinking, read from the template once.

    field   — message key that carries a turn's trace, or None if the template shows none;
    opener  — tag the generation prompt opens thinking with, or None if it opens none;
    closer  — literal tag that closes that block (or the template's own, if the prompt opens
              none), or None if unknown.

    A warning is printed when think_end_token (which splits completions) would not match the
    template's closer.
    """

    def __init__(self, model):
        render = model.apply_chat_template
        user = [{"role": "user", "content": _QUESTION}]
        try:
            base = render(user, add_generation_prompt=False)
        except Exception:
            base = ""
        generation_suffix = self._after(render(user, add_generation_prompt=True), base)

        # (field, opener, closer) for every field the template renders as a block before the
        # answer; fields rendered elsewhere (e.g. Olmo's function_calls) are not reasoning
        candidates = []
        for field in _message_fields(model.tokenizer.chat_template):
            message = {"role": "assistant", "content": _ANSWER, field: _TRACE}
            try:
                turn = self._after(render(user + [message], add_generation_prompt=False), base)
            except Exception:
                continue
            trace_at, answer_at = turn.find(_TRACE), turn.find(_ANSWER)
            if not 0 <= trace_at < answer_at:
                continue
            openers = _TAG.findall(turn[:trace_at])
            closers = _TAG.findall(turn[trace_at + len(_TRACE):answer_at])
            if openers and closers:
                candidates.append((field, openers[-1], closers[0]))

        prompt_end = generation_suffix.rstrip()
        opened = next((c for c in candidates if prompt_end.endswith(c[1])), None)
        chosen = opened or (candidates[0] if candidates else None)
        self.field = chosen[0] if chosen else None
        if opened:
            self.opener, self.closer = opened[1], opened[2]
        else:
            self.opener, self.closer = None, chosen[2] if chosen else None
            # fallback: the prompt ends with a tag the template has no reasoning field for;
            # it opens thinking if the pipeline's think_end_token matches its closing form
            tags = _TAG.findall(prompt_end)
            if tags and prompt_end.endswith(tags[-1]) and model.think_end_token:
                closer = "</" + tags[-1][1:]
                if model.think_end_token.fullmatch(closer):
                    self.opener, self.closer = tags[-1], closer
        if (
            self.opener
            and model.think_end_token
            and not model.think_end_token.fullmatch(self.closer)
        ):
            print(
                f"[mt_eval] WARNING: think_end_token {model.think_end_token.pattern!r} does "
                f"not match this template's closing tag {self.closer!r}; traces will not be "
                "split",
                flush=True,
            )

    @staticmethod
    def _after(text: str, prefix: str) -> str:
        return text[len(prefix):] if prefix and text.startswith(prefix) else text

    def prompt_opens_thinking(self, prompt: str) -> bool:
        """Whether this rendered prompt leaves a thinking block open for the model."""
        return bool(self.opener) and (prompt or "").rstrip().endswith(self.opener)

    def __repr__(self):
        return (
            f"ThinkingFormat(field={self.field!r}, opener={self.opener!r}, "
            f"closer={self.closer!r})"
        )


def unfinished_trace(generation, thinking: ThinkingFormat):
    """The trace of a generation whose thinking never closed, or None.

    Unfinished: the fork marked it truncated (no closing tag, stopped by length), or it
    stopped without a closing tag although the prompt left thinking open (the model ended
    inside its trace). Without a closing tag in a prompt that did not open thinking, the
    completion is a direct answer (the fork's rule), so None.
    """
    metadata = generation.metadata or {}
    if metadata.get("truncated"):
        return (metadata.get("reasoning") or "").strip()
    if metadata.get("has_think_end_token") is False and thinking.prompt_opens_thinking(
        generation.prompt
    ):
        return (generation.raw or "").strip()
    return None


class ThinkingHistory:
    """Assistant history messages, in the shape the model's template expects.

    Every assistant turn is sent as {"content": answer, <field>: trace}; the template decides
    whether the trace is shown (ifm) or dropped (Qwen, K2), and draws its own tags. Templates
    without a thinking field get the answer only.
    """

    def __init__(self, model):
        self.thinking = model.thinking

    def _message(self, content: str, trace: str) -> dict:
        message = {"role": "assistant", "content": content}
        if self.thinking.field:
            message[self.thinking.field] = trace
        return message

    def from_generation(self, generation) -> dict:
        """History message for a turn the model just produced: the answer as content and
        the trace (metadata.reasoning) in the field. A trace that never closed has no
        answer: empty content, the trace in the field."""
        unfinished = unfinished_trace(generation, self.thinking)
        if unfinished is not None:
            return self._message("", unfinished)
        trace = ((generation.metadata or {}).get("reasoning") or "").strip()
        return self._message(generation.text, trace)

    def from_content(self, content: str) -> dict:
        """History message for a turn we did not generate (a dataset-scripted turn): no trace,
        so the field is empty and the template renders it as it renders any empty trace."""
        return self._message(content, "")

    def message(self, message: dict) -> dict:
        """Pass a whole scripted message through, adding the field to assistant turns."""
        if message.get("role") != "assistant":
            return message
        return {**message, **self.from_content(message.get("content", ""))}
