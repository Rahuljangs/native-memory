"""Small explicit read/write and local-model interface for a .nmem file."""
import argparse
import json

from .store import MemoryFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True)
    parser.add_argument("--scope", default="default")
    sub = parser.add_subparsers(dest="command", required=True)
    put = sub.add_parser("remember")
    put.add_argument("key")
    put.add_argument("value", help="A JSON value, e.g. '\"cobalt\"'")
    put.add_argument("--source", default="user")
    delete = sub.add_parser("forget")
    delete.add_argument("key")
    sub.add_parser("show")
    export = sub.add_parser("export")
    export.add_argument("destination")
    export.add_argument("--facts-only", action="store_true", help="Omit disposable model tensors")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--model", required=True, help="Existing local MLX model directory")
    ask.add_argument("--mode", choices=["disk", "fresh", "hot"], default="disk")
    ask.add_argument("--max-tokens", type=int, default=32)
    ask.add_argument("--overrides", type=json.loads)
    args = parser.parse_args()
    with MemoryFile(args.file) as memory:
        if args.command == "remember":
            print(json.dumps({"revision": memory.put(args.key, json.loads(args.value),
                                                       source=args.source, scope=args.scope)}))
        elif args.command == "forget":
            print(json.dumps({"revision": memory.delete(args.key, scope=args.scope)}))
        elif args.command == "show":
            print(memory.snapshot(scope=args.scope).text)
        elif args.command == "export":
            memory.export(args.destination, include_artifacts=not args.facts_only)
            print(args.destination)
        else:
            from contextloft.mlx_backend import MLXBackend
            from .host import NativeMemoryHost
            host = NativeMemoryHost(MLXBackend(args.model))
            result = host.ask(memory, args.question, scope=args.scope, overrides=args.overrides,
                              mode=args.mode, max_tokens=args.max_tokens)
            print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
