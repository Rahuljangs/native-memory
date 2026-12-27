"""Finite canonical-call trie masking for local MLX, with lazy runtime imports.

Only public schema-derived calls may be supplied. This is syntax restriction,
not likelihood scoring of complete candidates and not semantic answer selection.
"""
from __future__ import annotations

import time

from interface import canonical, fingerprint


class TokenTrie:
    def __init__(self, token_sequences, eos_token_ids):
        self.root = {}
        self.eos = frozenset(eos_token_ids)
        if not self.eos or any(type(t) is not int or t < 0 for t in self.eos):
            raise ValueError("At least one valid EOS token is required")
        self.sequences = set()
        for sequence in token_sequences:
            sequence = tuple(sequence)
            if not sequence or any(type(t) is not int or t < 0 or t in self.eos for t in sequence):
                raise ValueError("Candidate tokens must be nonempty integers without EOS")
            self.sequences.add(sequence)
            node = self.root
            for token in sequence:
                node = node.setdefault(token, {})
            node[None] = True
        if not self.sequences:
            raise ValueError("No legal candidates")
        self.max_tokens = max(map(len, self.sequences)) + 1

    def allowed_next(self, prefix):
        node = self.root
        ended = False
        for token in prefix:
            if ended:
                if token not in self.eos:
                    raise ValueError("Non-EOS token after a completed call")
                continue
            if token in self.eos and None in node:
                ended = True
            elif token in node:
                node = node[token]
            else:
                raise ValueError("Token prefix is outside the legal call trie")
        if ended:
            return sorted(self.eos)  # Native generate_step performs one-token lookahead.
        return sorted({token for token in node if token is not None} | (self.eos if None in node else set()))

    def accepts(self, tokens):
        values = list(tokens)
        if values and values[-1] in self.eos:
            values.pop()
        return tuple(values) in self.sequences


def compile_trie(tokenizer, allowed_calls, eos_token_ids):
    texts = sorted({canonical(call) for call in allowed_calls})
    if len(texts) != len(allowed_calls):
        raise ValueError("Duplicate legal calls")
    sequences = []
    for text in texts:
        tokens = [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]
        decoded = tokenizer.decode(tokens, skip_special_tokens=False)
        if decoded != text:
            raise ValueError("Tokenizer does not exactly round-trip a canonical call")
        sequences.append(tokens)
    return TokenTrie(sequences, eos_token_ids)


class TrieLogitsProcessor:
    """Mask after the complete prompt prefix; no read of observations or task gold."""
    def __init__(self, trie, prompt_tokens):
        self.trie = trie
        self.prompt_tokens = tuple(prompt_tokens)
        self.steps = 0

    def allowed_for_tokens(self, token_history):
        values = list(token_history)
        if tuple(values[:len(self.prompt_tokens)]) != self.prompt_tokens:
            raise ValueError("Native logits-processor history does not match full prompt")
        self.steps += 1
        return self.trie.allowed_next(values[len(self.prompt_tokens):])

    def __call__(self, token_history, logits):
        import mlx.core as mx
        allowed = self.allowed_for_tokens(token_history.tolist())
        if not allowed or max(allowed) >= logits.shape[-1]:
            raise ValueError("No valid in-vocabulary continuation")
        mask = mx.full(logits.shape, float("-inf"), dtype=logits.dtype)
        indices = mx.array(allowed, dtype=mx.int32)
        mask[:, indices] = logits[:, indices]
        return mask


def generate(backend, messages, *, mode, allowed_calls, max_tokens=192):
    """Generate one fresh-state call through actual mlx_lm.generate_step.

    Caller owns the GPU lock. Both modes get identical messages, schema-derived
    action availability, tokenizer settings and budget. Invalid prompt-only
    output is returned unchanged; the runner must count its rejected action.
    """
    if mode not in ("prompt_only", "constrained"):
        raise ValueError("Unknown decoder mode")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("Positive max_tokens required")
    # Importing this module itself never imports MLX or loads a model.
    import mlx.core as mx
    from mlx_lm.generate import generate_step

    started = time.perf_counter()
    tokens = [int(t) for t in backend.tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)]
    if not tokens or len(tokens) + max_tokens > backend.max_context_tokens:
        raise ValueError("Empty prompt or context overflow")
    trie = compile_trie(backend.tokenizer, allowed_calls, backend.eos_token_ids)
    if max_tokens < trie.max_tokens:
        raise ValueError("Budget is too small to complete every permitted call plus EOS")
    processor = TrieLogitsProcessor(trie, tokens) if mode == "constrained" else None
    state = backend.new_state()
    iterator = generate_step(mx.array(tokens, dtype=mx.int32), backend.model,
                            max_tokens=max_tokens, prompt_cache=state,
                            prefill_step_size=backend.chunk_size,
                            logits_processors=[processor] if processor else None)
    output = []
    stopped_on_eos = False
    try:
        for token, _ in iterator:
            output.append(int(token))
            if token in backend.eos_token_ids:
                stopped_on_eos = True
                break
    finally:
        iterator.close()
        mx.eval([layer.state for layer in state])
        backend.synchronize()
        del state
    if mode == "constrained" and (not stopped_on_eos or not trie.accepts(output)):
        raise RuntimeError("Constrained generation did not finish a permitted call")
    text = backend.tokenizer.decode(output, skip_special_tokens=True).strip()
    return {"text": text, "token_ids": output, "input_tokens": len(tokens),
            "seconds": time.perf_counter() - started, "stopped_on_eos": stopped_on_eos,
            "decoder": {"mode": mode, "algorithm": "greedy" if processor is None else "greedy finite canonical-call token trie",
                        "legal_call_count": len(allowed_calls), "legal_calls_sha256": fingerprint(sorted(allowed_calls, key=canonical)),
                        "candidate_max_tokens_with_eos": trie.max_tokens,
                        "logits_processor_steps": processor.steps if processor else 0}}
