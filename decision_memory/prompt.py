"""Tacit-4B's choice prompt and a narrowly verified Qwen3 token boundary.

Prompt wording/readout labels adapted from Apache-2.0 licensed tacit_decision.py,
morriszjm/Tacit-4B revision af3fa1dc3cd98f937ab2ccedd4df8613fce5f1e5.
The original file is retained in decision_models/reference with its LICENSE.
No downloaded Python is imported or executed.
"""
from __future__ import annotations

import hashlib
import json
import string

MODEL_REPO = "morriszjm/Tacit-4B"
MODEL_REVISION = "af3fa1dc3cd98f937ab2ccedd4df8613fce5f1e5"
UPSTREAM_PROMPT_SHA256 = "9ea93535f3dec625da8e80f412739ffeafa6218dd07a2de50fe9ffaa4e1cc4fa"
CHAT_TEMPLATE_SHA256 = "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"
SYSTEM = ("You are a decision function. You will be given a state and one question. "
          "Reply with the answer label only: no words, no punctuation, no explanation.")
REGEX = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
PRETOKENIZER = {"type": "Sequence", "pretokenizers": [
    {"type": "Split", "pattern": {"Regex": REGEX}, "behavior": "Isolated", "invert": False},
    {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
]}
CHAT_PREFIX = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"
CHAT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class DecisionPrefixMismatch(ValueError):
    """The certified prompt/tokenization boundary is not satisfied."""


def validate_choice(question, options):
    if type(question) is not str or not question.strip():
        raise ValueError("question must be a nonempty string")
    if not isinstance(options, (list, tuple)) or not 2 <= len(options) <= 26:
        raise ValueError("choice requires 2 to 26 options")
    opts = list(options)
    if any(type(x) is not str or not x.strip() for x in opts) or len(set(opts)) != len(opts):
        raise ValueError("options must be distinct nonempty strings")
    return opts, list(string.ascii_uppercase[:len(opts)])


def user_prompt(state, question, options):
    opts, labels = validate_choice(question, options)
    return (f"State:\n{state if state else '(empty)'}\n\nQuestion: {question}\nOptions:\n"
            + "\n".join(f"{label}. {option}" for label, option in zip(labels, opts))
            + "\nAnswer with the letter only.")


def native_prompt(tokenizer, state, question, options):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": user_prompt(state, question, options)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def encode(tokenizer, text):
    result = list(tokenizer.encode(text, add_special_tokens=False))
    if not result or any(type(x) is not int or x < 0 for x in result):
        raise DecisionPrefixMismatch("Tokenizer must return nonempty nonnegative integer IDs")
    return result


class TacitChoicePrompt:
    """No history tokenization on queries, under the pinned tokenizer contract.

    The checkpoint ends with ASCII ``Question``; the suffix begins ``: ``.
    NFC cannot compose over n+colon. The pinned regex isolates letters from
    that colon, and BPE cannot merge across pretokenizer pieces. Added tokens
    contain no colon and cannot span this split. Thus encoding each side
    equals encoding their concatenation, including for arbitrary question text.
    Full native-template equality remains independently inspectable via audit().
    Tokenizer/model internals must be immutable after construction, as required
    by the underlying backend; replacing the tokenizer object is rejected.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self._owner = id(tokenizer)
        self._template = getattr(tokenizer, "chat_template", None)
        if not isinstance(self._template, str) or hashlib.sha256(self._template.encode()).hexdigest() != CHAT_TEMPLATE_SHA256:
            raise DecisionPrefixMismatch("Only the pinned Tacit/Qwen3 chat template is supported")
        try:
            raw = tokenizer.backend_tokenizer.to_str()
            data = json.loads(raw)
            model = data["model"]
            if (data["normalizer"] != {"type": "NFC"} or data["pre_tokenizer"] != PRETOKENIZER
                    or model["type"] != "BPE" or model.get("dropout") is not None
                    or model.get("continuing_subword_prefix") not in (None, "")
                    or model.get("end_of_word_suffix") not in (None, "")
                    or model.get("ignore_merges", False) is not False
                    or data.get("truncation") is not None or data.get("padding") is not None):
                raise ValueError("Unsupported normalization, BPE, or truncation policy")
            for token in data["added_tokens"]:
                content = token["content"]
                if (not content.startswith("<") or not content.endswith(">") or ":" in content
                        or any(token[k] is not False for k in ("lstrip", "rstrip", "normalized", "single_word"))):
                    raise ValueError("Added-token matching could cross the certified boundary")
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise DecisionPrefixMismatch("Tokenizer does not satisfy the Qwen3 boundary contract") from error
        self.identity = {"tokenizer_json_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                         "chat_template_sha256": CHAT_TEMPLATE_SHA256,
                         "upstream_prompt_sha256": UPSTREAM_PROMPT_SHA256,
                         "prompt_source_model": MODEL_REPO, "prompt_source_revision": MODEL_REVISION,
                         "boundary": "ASCII Question|colon-space; NFC + isolated Qwen3 regex + BPE"}
        self._anchor_ids = encode(tokenizer, "Question")
        self._label_ids = []
        for label in string.ascii_uppercase:
            for candidate in (label, " " + label):
                tokens = encode(tokenizer, candidate)
                if len(tokens) == 1:
                    self._label_ids.append(tokens[0])
                    break
            else:
                raise DecisionPrefixMismatch("A choice label is not a singleton token")
        if len(set(self._label_ids)) != len(self._label_ids):
            raise DecisionPrefixMismatch("Choice label tokens collide")
        # Pin the native template's actual no-tools, two-message branch too.
        probe = user_prompt("probe", "probe?", ["first", "second"])
        if native_prompt(tokenizer, "probe", "probe?", ["first", "second"]) != CHAT_PREFIX + probe + CHAT_SUFFIX:
            raise DecisionPrefixMismatch("Native chat renderer differs from the pinned envelope")

    def check(self, tokenizer):
        if id(tokenizer) != self._owner or tokenizer.chat_template != self._template:
            raise DecisionPrefixMismatch("Tokenizer object or chat template changed")

    def prefix_text(self, state):
        if type(state) is not str:
            raise TypeError("state_text must be a string")
        return CHAT_PREFIX + f"State:\n{state if state else '(empty)'}\n\nQuestion"

    def prefix_tokens(self, state):
        return encode(self.tokenizer, self.prefix_text(state))

    def query(self, question, options):
        opts, labels = validate_choice(question, options)
        suffix_text = (f": {question}\nOptions:\n"
                       + "\n".join(f"{label}. {option}" for label, option in zip(labels, opts))
                       + "\nAnswer with the letter only." + CHAT_SUFFIX)
        suffix = encode(self.tokenizer, suffix_text)
        # This bounded check tokenizes the query twice, never the stored state.
        if encode(self.tokenizer, "Question" + suffix_text) != self._anchor_ids + suffix:
            raise DecisionPrefixMismatch("Query violates the certified token boundary")
        ids = self._label_ids[:len(labels)]
        # Token labels are actual continuations at the trained answer boundary.
        for label, token in zip(labels, ids):
            if encode(self.tokenizer, CHAT_SUFFIX + label) != encode(self.tokenizer, CHAT_SUFFIX) + [token]:
                raise DecisionPrefixMismatch("Choice label does not align at the answer boundary")
        return suffix, opts, labels, ids

    def audit(self, state, question, options):
        """Explicit offline full-history rendering check, outside normal decide()."""
        suffix, _, _, _ = self.query(question, options)
        full_text = native_prompt(self.tokenizer, state, question, options)
        # Build the tail directly: the state's own text may contain Question.
        expected_text = self.prefix_text(state) + f": {question}\nOptions:\n" + "\n".join(
            f"{lab}. {opt}" for lab, opt in zip(string.ascii_uppercase, options)) + "\nAnswer with the letter only." + CHAT_SUFFIX
        full = encode(self.tokenizer, full_text)
        if full_text != expected_text or full != self.prefix_tokens(state) + suffix:
            raise DecisionPrefixMismatch("Native full prompt is not the exact compiled prefix plus suffix")
        return full
