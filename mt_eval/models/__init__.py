"""Model side of mt_eval, laid out like lm_eval.models.

* multiturn.py — MultiTurnLM: tokenizer, chat template, generation through an engine;
* dummy.py     — DummyLLM, the CPU engine behind --model dummy;
* thinking.py  — ThinkingFormat (read from the chat template) and history messages.
"""

from .multiturn import Generation, MultiTurnLM, parse_model_args
from .thinking import ThinkingHistory

__all__ = ["Generation", "MultiTurnLM", "ThinkingHistory", "parse_model_args"]
