import json
import sys

from ..agent.statement import statement


def main(args):
    text = args.text
    if text is None and args.audio is None:
        if sys.stdin.isatty():
            text = input("statement> ")
        else:
            text = sys.stdin.read()
    record = statement(text, audio=args.audio, language=args.language,
                       weights=args.weights, max_new_tokens=args.max_new_tokens,
                       strict=not args.loose)
    json.dump(record, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
