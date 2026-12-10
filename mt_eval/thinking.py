"""Thinking, as the model's own chat template formats it.

Templates disagree on how a reasoning trace is shown, and only the template knows:

* which message field carries an assistant turn's trace (`reasoning_content` for Qwen,
  `think` / `think_fast` / `think_faster` for K2 and the ifm/Jais-3 family, none for gemma-4
  or Olmo), and whether earlier turns show it at all (Qwen and K2 drop it, ifm shows it);
* which tag the generation prompt opens thinking with (`<think>`, `<ifm|think_faster>`, ...),
  if it opens one, and which tag closes it.

`ThinkingFormat` reads all of this from the template by rendering probe messages, so no tag or
field list is hard-coded. History then always sends an earlier assistant turn as
``{"content": answer, <field>: trace}`` and lets the template decide what the model sees.

Fallback, used only when the template never renders a trace: the parent's `think_end_token`
(the regex the pipeline also gives lm-eval) confirms a tag the prompt ends with as a thinking
opener (Olmo opens `<think>` but has no reasoning field).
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
              none), or None if unknown;
    closing_pattern — regex that ends a trace in a completion: the pipeline's think_end_token
              when set, else the escaped closer.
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
                if re.fullmatch(model.think_end_token, closer):
                    self.opener, self.closer = tags[-1], closer
        self.closing_pattern = model.think_end_token or (
            re.escape(self.closer) if self.closer else None
        )
        if self.opener and self.closer and not re.fullmatch(self.closing_pattern, self.closer):
            print(
                f"[mt_eval] WARNING: think_end_token {self.closing_pattern!r} does not match "
                f"this template's closing tag {self.closer!r}; traces will not be split",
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


def split_trace(generation, closing_pattern=None):
    """(trace, answer) for a completed generation.

    Prefers the wrapper's own metadata split, then the raw text split at the last closing tag.
    No closing tag means a direct answer: the whole completion is the answer and there is no
    trace to carry (the post-processed text, else metadata.reasoning, where the parser parks a
    completion it could not split).
    """
    metadata = getattr(generation, "metadata", None) or {}
    trace = (metadata.get("reasoning") or "").strip()
    if trace and metadata.get("matched_think_end_token"):
        return trace, generation.text

    raw = (getattr(generation, "raw", None) or "").strip()
    if closing_pattern:
        matches = list(re.finditer(closing_pattern, raw))
        if matches:
            last = matches[-1]
            return raw[: last.start()].strip(), raw[last.end():].lstrip()

    return "", (generation.text.strip() or trace or raw)


def missing_close_trace(generation, thinking: ThinkingFormat):
    """The unfinished reasoning trace of a generation, or None for a completed one.

    A completion without a closing tag is unfinished when the parser saw a thinking run with
    no close (metadata), or when the rendered prompt left a thinking block open; otherwise it
    is a direct answer (thinking off, or closed by the template in the prompt).
    """
    metadata = getattr(generation, "metadata", None) or {}
    raw = (getattr(generation, "raw", None) or "").strip()
    if not raw:
        return None
    if thinking.closing_pattern and re.search(thinking.closing_pattern, raw):
        return None

    text = (getattr(generation, "text", None) or "").strip()
    parser_detected_missing_close = metadata.get("has_think_end_token") is False or (
        not text and bool(metadata.get("reasoning"))
    )
    if parser_detected_missing_close or thinking.prompt_opens_thinking(
        getattr(generation, "prompt", "")
    ):
        return (metadata.get("reasoning") or raw).strip()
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
        """History message for a turn the model just produced.

        A trace that never closed has no answer: the turn is shown with empty content and
        the trace in the thinking field.
        """
        unfinished = missing_close_trace(generation, self.thinking)
        if unfinished is not None:
            return self._message("", unfinished)
        trace, answer = split_trace(generation, self.thinking.closing_pattern)
        return self._message(answer, trace)

    def from_content(self, content: str) -> dict:
        """History message for a turn we did not generate (a dataset-scripted turn): no trace,
        so the field is empty and the template renders it as it renders any empty trace."""
        return self._message(content, "")

    def message(self, message: dict) -> dict:
        """Pass a whole scripted message through, adding the field to assistant turns."""
        if message.get("role") != "assistant":
            return message
        return {**message, **self.from_content(message.get("content", ""))}
