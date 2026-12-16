"""MultiTurnLM — generation for multi-turn, message-list prompting, with the lm-eval fork's
own vLLM generation rules.

What is shared with the fork's `vllm` model is not reimplemented: MultiTurnLM borrows the
fork's VLLM methods (see `_FORK_METHODS`), so both harnesses resolve generation kwargs, fit
each prompt into the context window (max_model_len, incl. -1 = read it from the engine;
truncation_side; min_gen_toks), split a completion at `think_end_token` and record the same
completion metadata, byte for byte. A change in the fork applies here unchanged.

What is multi-turn only lives here and in thinking.py: rendering whole conversations through
the chat template, the history messages (ThinkingHistory) and the engine switch (`dummy`).
"""

import json
import sys
import types
from types import SimpleNamespace
from unittest import mock

from lm_eval.models.utils import compile_think_end_token
from lm_eval.utils import simple_parse_args_string

from .thinking import ThinkingFormat


def _fork_vllm_class():
    """The fork's VLLM class. Without vLLM installed (CPU, --model dummy) its module is
    imported against placeholder vllm modules, which are removed again right after: the
    borrowed methods never call vLLM."""
    try:
        from lm_eval.models.vllm_causallms import VLLM

        return VLLM
    except ModuleNotFoundError as error:
        if not (error.name or "").startswith("vllm"):
            raise
    stubs = {
        name: types.ModuleType(name)
        for name in ("vllm", "vllm.lora", "vllm.lora.request", "vllm.tokenizers")
    }
    for name in ("LLM", "SamplingParams", "TokensPrompt"):
        setattr(stubs["vllm"], name, type(name, (), {}))
    stubs["vllm.lora.request"].LoRARequest = type("LoRARequest", (), {})
    stubs["vllm.tokenizers"].get_tokenizer = None
    real_version = sys.modules["importlib.metadata"].version

    def version(package):
        return "0" if package == "vllm" else real_version(package)

    with mock.patch("importlib.metadata.version", version):
        sys.modules.update(stubs)
        try:
            from lm_eval.models.vllm_causallms import VLLM
        finally:
            for name in stubs:
                sys.modules.pop(name, None)
    return VLLM


# The fork's VLLM members MultiTurnLM uses as its own (same attribute names as the fork):
_FORK_METHODS = (
    "modify_gen_kwargs",  # gen_kwargs -> SamplingParams kwargs, stop strings, max_gen_toks
    "max_length",  # max_model_len; None / -1 -> the window the engine chose
    "_plan_generation",  # per-request prompt tokens + budget (truncation_side, min_gen_toks)
    "_raise_prompts_too_long",
    "_log_generation_plan",
    "_process_completion",  # answer + metadata: split at think_end_token, truncated rule
    "_count_split_tokens",
    "_encode_metadata_text",
    "_decode_metadata_ids",
    "_find_last_subsequence",
    "_token_index_for_char",
)


def parse_model_args(arg_string: str) -> dict:
    """The pipeline passes model_args as a JSON object (helpers.get_model_args); plain
    lm-eval invocations pass csv k=v. Accept both."""
    arg_string = arg_string.strip()
    if arg_string.startswith("{"):
        return json.loads(arg_string)
    return simple_parse_args_string(arg_string)


class Generation:
    """One completion: post-processed text (== resps[0][0]), the raw generation, the
    rendered prompt (== arguments.gen_args_0.arg_0) and the completion metadata, written as
    generation_metadata[0][0] only when `logged` (log_completion_metadata)."""

    __slots__ = ("text", "raw", "prompt", "metadata", "logged")

    def __init__(self, text, raw, prompt, metadata, logged=True):
        self.text = text
        self.raw = raw
        self.prompt = prompt
        self.metadata = metadata
        self.logged = logged


class MultiTurnLM:
    """Tokenizer + chat template + engine, driven by the model_args the pipeline builds.

    engine="vllm" runs vllm.LLM; engine="dummy" replaces only the engine
    (mt_eval.models.dummy.DummyLLM, CPU, no weights) and runs everything else as is.

    Model args consumed here, with the fork's names and defaults: pretrained,
    max_model_len / max_length, enable_thinking, chat_template_args, think_end_token,
    log_completion_metadata, max_gen_toks, truncation_side, min_gen_toks, trust_remote_code.
    Everything else (dtype, seed, gpu_memory_utilization, tensor_parallel_size, ...) goes to
    vllm.LLM, like the fork forwards its kwargs.
    """

    _DEFAULT_MAX_LENGTH = 2048
    data_parallel_size = 1  # max_length reads the window from the single engine

    def __init__(
        self,
        pretrained: str,
        engine: str = "vllm",
        system_instruction: str = None,
        max_model_len=None,
        max_length=None,
        enable_thinking: bool = None,
        chat_template_args: dict = None,
        think_end_token: str = None,
        log_completion_metadata: bool = False,
        max_gen_toks: int = 256,
        truncation_side: str = "none",
        min_gen_toks: int = 1,
        trust_remote_code: bool = False,
        **vllm_kwargs,
    ):
        from transformers import AutoTokenizer

        assert max_length is None or max_model_len is None, (
            "Either max_length or max_model_len may be provided, but not both"
        )
        if truncation_side not in TRUNCATION_SIDES:
            raise ValueError(
                f"truncation_side must be one of {TRUNCATION_SIDES}, got {truncation_side!r}"
            )
        if int(min_gen_toks) < 1:
            raise ValueError(f"min_gen_toks must be at least 1, got {min_gen_toks}")
        self.pretrained = pretrained
        self.system_instruction = system_instruction
        self.think_end_token = compile_think_end_token(think_end_token)
        # whether records carry generation_metadata (the fork's log_completion_metadata);
        # the borrowed _process_completion always builds the full metadata, because the
        # history needs the trace it splits off
        self.record_completion_metadata = log_completion_metadata
        self.log_completion_metadata = True
        self.max_gen_toks = int(max_gen_toks)
        self.truncation_side = truncation_side
        self.min_gen_toks = int(min_gen_toks)
        self.chat_template_args = dict(chat_template_args or {})
        # fork behavior: enable_thinking inside chat_template_args wins over the top-level arg
        self.enable_thinking = self.chat_template_args.pop("enable_thinking", enable_thinking)
        if self.enable_thinking and self.think_end_token is None:
            raise ValueError(
                f"Got enable_thinking={self.enable_thinking}, but think_end_token=None. "
                "think_end_token is required when using `enable_thinking=True`."
            )
        self._max_length = max_model_len if max_model_len is not None else max_length

        self.tokenizer = AutoTokenizer.from_pretrained(
            pretrained, trust_remote_code=trust_remote_code
        )
        self.thinking = ThinkingFormat(self)

        self.model_args = {
            "model": pretrained,
            "trust_remote_code": trust_remote_code,
            "max_model_len": int(self._max_length) if self._max_length else None,
            **vllm_kwargs,
        }
        if engine == "dummy":
            from .dummy import DummyLLM

            self.model = DummyLLM(self, self.model_args["max_model_len"])
            self._sampling_params = SimpleNamespace
        else:
            from vllm import LLM, SamplingParams

            self.model = LLM(**self.model_args)
            self._sampling_params = SamplingParams

        print(
            f"[mt_eval] model={pretrained} engine={engine} window={self.max_length} "
            f"enable_thinking={self.enable_thinking} "
            f"chat_template_args={self.chat_template_args} "
            f"think_end_token={'set' if self.think_end_token else None} {self.thinking}",
            flush=True,
        )

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    # ------------------------------------------------------------------ rendering

    def apply_chat_template(self, messages: list, add_generation_prompt: bool = True) -> str:
        """Render a message list with the model's own template and thinking config; history
        messages are passed as built (thinking.ThinkingHistory), never rewritten here."""
        if self.system_instruction:
            messages = [
                {"role": "system", "content": self.system_instruction},
                *messages,
            ]
        kwargs = dict(
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=self.enable_thinking,
            **self.chat_template_args,
        )
        try:
            return self.tokenizer.apply_chat_template(messages, **kwargs)
        except Exception:
            # fork fallback: some templates reject a system role
            return self.tokenizer.apply_chat_template(
                [m for m in messages if m["role"] != "system"], **kwargs
            )

    def tok_encode(self, prompt: str) -> list:
        # chat-templated strings already carry their special tokens (e.g. gemma's <bos>)
        return self.tokenizer(prompt, add_special_tokens=False).input_ids

    # ------------------------------------------------------------------ generation

    def _eos(self) -> str:
        """The decoded eot token, as the fork's generate_until resolves it."""
        eos = (
            self.tokenizer.decode(self.eot_token_id) if self.eot_token_id is not None else ""
        )
        if not eos and getattr(self.tokenizer, "eos_token", None):
            eos = self.tokenizer.eos_token
        return eos

    def generate_batch(self, conversations: list, gen_kwargs: dict, task: str = None) -> list:
        """One completion per message list, batched through the engine; a Generation per
        conversation, in order. Prompt fitting, sampling params, the answer and the metadata
        follow the fork's VLLM.generate_until; `task` labels the fitting summary."""
        prompts = [self.apply_chat_template(conv) for conv in conversations]
        eos = self._eos()
        requests = [SimpleNamespace(task_name=task or "mt_eval")] * len(prompts)
        plans = self._plan_generation(
            requests, [self.tok_encode(p) for p in prompts], [gen_kwargs] * len(prompts), eos
        )
        kwargs, until, _ = self.modify_gen_kwargs(
            gen_kwargs, eos=eos, default_max_gen_toks=self.max_gen_toks
        )
        # fork: with thinking, task stops would cut inside the trace, so only eos goes to the
        # engine; the task stops are applied to the answer afterwards
        stop = [s for s in until if s == eos] if self.think_end_token else until
        outputs = self.model.generate(
            [{"prompt_token_ids": plan["tokens"]} for plan in plans],
            [
                self._sampling_params(max_tokens=plan["max_gen_toks"], stop=stop, **kwargs)
                for plan in plans
            ],
        )

        generations = []
        for prompt, plan, output in zip(prompts, plans, outputs):
            completion = output.outputs[0]
            text, metadata = self._process_completion(completion, until)
            generations.append(
                Generation(
                    text=text,
                    raw=completion.text,
                    prompt=prompt,
                    metadata=metadata | plan["metadata"],
                    logged=self.record_completion_metadata,
                )
            )
        return generations


_VLLM = _fork_vllm_class()
TRUNCATION_SIDES = sys.modules[_VLLM.__module__].TRUNCATION_SIDES
for _name in _FORK_METHODS:
    setattr(MultiTurnLM, _name, _VLLM.__dict__[_name])
