"""DummyLLM — stands in for vllm.LLM so every task runs on CPU, with no model weights.

Only the engine is replaced (`--model dummy`): the tokenizer, chat template, thinking format,
history, window fitting and metadata are MultiTurnLM's real code. Completions are
deterministic and shaped like the model's own:

* when the rendered prompt opens a thinking block (or the run thinks and the template knows its
  closing tag), a trace closed with the template's tag, then an answer;
* otherwise just an answer;
* each numbered by request, so a later turn's prompt shows which earlier answer it carries;
* cut at max_tokens like vLLM, with finish_reason "length" — a small max_gen_toks exercises
  the unfinished-trace path end to end.
"""

from types import SimpleNamespace

# window reported when the model args give none (vLLM would read the model config)
DEFAULT_MAX_MODEL_LEN = 32768


class DummyLLM:
    """The surface of vllm.LLM that MultiTurnLM uses: llm_engine.model_config and generate()."""

    def __init__(self, model, max_model_len=None):
        self.model = model
        self.llm_engine = SimpleNamespace(
            # None or -1 (auto-fit): vLLM would pick the window; report the default
            model_config=SimpleNamespace(
                max_model_len=max_model_len
                if max_model_len and max_model_len > 0
                else DEFAULT_MAX_MODEL_LEN
            )
        )
        self.requests = 0

    def generate(self, inputs, sampling_params):
        outputs = []
        for request, params in zip(inputs, sampling_params):
            self.requests += 1
            prompt = self.model.tokenizer.decode(request["prompt_token_ids"])
            outputs.append(
                SimpleNamespace(outputs=[self.complete(self.text_for(prompt), params.max_tokens)])
            )
        return outputs

    def text_for(self, prompt: str) -> str:
        thinking = self.model.thinking
        answer = f"dummy answer {self.requests}"
        thinks = thinking.prompt_opens_thinking(prompt) or (
            self.model.enable_thinking and self.model.think_end_token and thinking.closer
        )
        if thinks and thinking.closer:
            return f"dummy reasoning {self.requests}\n{thinking.closer}\n\n{answer}"
        return answer

    def complete(self, text: str, max_tokens=None, finish_reason="stop", stop_reason=None):
        """A vLLM-like completion of `text`, cut at max_tokens (None: never cut)."""
        token_ids = self.model.tok_encode(text)
        if max_tokens is not None and len(token_ids) > max_tokens:
            token_ids = token_ids[:max_tokens]
            text = self.model.tokenizer.decode(token_ids)
            finish_reason, stop_reason = "length", None
        return SimpleNamespace(
            text=text, token_ids=token_ids, finish_reason=finish_reason, stop_reason=stop_reason
        )
