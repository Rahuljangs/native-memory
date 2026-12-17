"""Local command-line entry point; --help never loads the model or accelerator."""
import argparse
import json
import os
from pathlib import Path
import sys
import time


def parser():
    p = argparse.ArgumentParser(description='Generate with lossless persistent prefix/session state.')
    p.add_argument('--model-path', type=Path, help='Existing local MLX-compatible model directory')
    p.add_argument('--store', type=Path, default=Path('.bridge-state'))
    p.add_argument('--dtype', choices=['native', 'fp32'], default='native')
    p.add_argument('--chunk', type=int, default=512, help='Pinned native prefill block size')
    p.add_argument('--disk-mib', type=int, default=1024, help='Committed checkpoint+metadata budget')
    p.add_argument('--ram-mib', type=int, default=0, help='Retained inactive KV tensor budget; active model extra')
    p.add_argument('--max-tokens', type=int, default=64)
    p.add_argument('--no-grow', action='store_true', help='Read existing prefixes without admitting new states')
    p.add_argument('--session', help='Strict incremental session; requires a complete --tokens-file history')
    p.add_argument('--reset-session', action='store_true', help='Explicitly reset --session before this request')
    p.add_argument('--json', action='store_true', help='Emit answer, token IDs, full new history and cache statistics')
    p.add_argument('--stream', action='store_true', help='Emit provisional token IDs as JSON lines, then one complete result')
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--prompt', help='One user message, encoded with the model chat template')
    source.add_argument('--prompt-file', type=Path, help='UTF-8 text encoded as one user message')
    source.add_argument('--messages-file', type=Path, help='JSON chat messages encoded with the model template')
    source.add_argument('--tokens-file', type=Path, help='JSON array of complete effective input token IDs')
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.session and not args.tokens_file:
        p.error('--session requires --tokens-file, including all prior emitted IDs and new input')
    if args.reset_session and not args.session:
        p.error('--reset-session requires --session')
    if args.disk_mib < 0 or args.ram_mib < 0:
        p.error('Memory and storage budgets must be nonnegative')
    project = Path(__file__).resolve().parent.parent
    if args.model_path is None:
        record = project / 'local_benchmark/model_record.json'
        if not record.exists():
            p.error('Provide --model-path to an existing local model directory')
        args.model_path = Path(json.loads(record.read_text())['local_path'])
    # The CLI uses existing local files; loading must not trigger a download.
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
    try:
        from .mlx_backend import MLXBackend
        from .engine import StateBridge
        started = time.perf_counter()
        backend = MLXBackend(args.model_path, dtype=args.dtype, chunk_size=args.chunk)
        load_seconds = time.perf_counter() - started
        request_start = time.perf_counter()
        if args.tokens_file:
            tokens = json.loads(args.tokens_file.read_text())
            if not isinstance(tokens, list):
                raise ValueError('The tokens file must contain a JSON array')
        else:
            if args.messages_file:
                messages = json.loads(args.messages_file.read_text())
                if not isinstance(messages, list) or not messages:
                    raise ValueError('The messages file must contain a nonempty JSON message list')
            else:
                text = args.prompt if args.prompt is not None else args.prompt_file.read_text()
                messages = [{'role': 'user', 'content': text}]
            tokens = backend.tokenizer.apply_chat_template(messages, tokenize=True,
                                                          add_generation_prompt=True)
        with StateBridge(backend, args.store, args.disk_mib * 2**20,
                         args.ram_mib * 2**20, grow=not args.no_grow) as bridge:
            if args.reset_session:
                bridge.reset_session(args.session)
            emitted = 0
            def emit(token_id, _logprobs):
                nonlocal emitted
                print(json.dumps({'type': 'token', 'index': emitted,
                                  'token_id': token_id}), flush=True)
                emitted += 1
            result = bridge.generate(tokens, max_tokens=args.max_tokens, session_id=args.session,
                                     on_token=emit if args.stream else None)
            display_tokens = result.token_ids[:-1] if result.stopped_on_eos else result.token_ids
            answer = backend.decode(display_tokens)
        if args.json or args.stream:
            payload = {
                'text': answer, 'token_ids': result.token_ids,
                'history_token_ids': tokens + result.token_ids,
                'stopped_on_eos': result.stopped_on_eos,
                'cache_source': result.cache_source, 'reused_tokens': result.reused_tokens,
                'admitted_prefix_tokens': result.admitted_prefix_tokens,
                'engine_seconds': result.seconds,
                'request_seconds_including_open_close': time.perf_counter()-request_start,
                'model_startup_seconds': load_seconds,
                'events': result.events, 'stats': result.stats,
                'timings': result.timings, 'request_id': result.request_id,
                'session_committed': result.session_committed,
            }
            if args.stream:
                payload['type'] = 'complete'
            print(json.dumps(payload, ensure_ascii=False, indent=None if args.stream else 2), flush=True)
        else:
            print(answer)
    except (ValueError, TypeError, RuntimeError, OSError) as error:
        print(f'storage_bridge: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
