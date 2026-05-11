from __future__ import annotations

import argparse
import json

from studio.studio import ContentStudio


def main() -> None:
    parser = argparse.ArgumentParser(prog="studio")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest")
    ingest_parser.add_argument("--path", required=True)
    ingest_parser.add_argument("--collection", required=True)

    create_parser = subparsers.add_parser("create")
    create_parser.add_argument("--topic", required=True)
    create_parser.add_argument("--collection", required=True)

    args = parser.parse_args()
    studio = ContentStudio()
    if args.command == "ingest":
        result = studio.ingest_documents(args.path, args.collection)
    else:
        result = studio.create_article(args.topic, args.collection)
    print(json.dumps(studio.to_dict(result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
