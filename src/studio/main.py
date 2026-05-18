from __future__ import annotations

import argparse
import json

from studio.config import StudioConfig
from studio.demo import run_local_demo
from studio.doctor import build_doctor_report
from studio.evaluation import compare_chunking_strategies, run_evaluation_report
from studio.release import build_release_info
from studio.smoke import run_milvus_smoke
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

    subparsers.add_parser("collections")

    drop_collection_parser = subparsers.add_parser("drop-collection")
    drop_collection_parser.add_argument("--collection", required=True)
    drop_collection_parser.add_argument("--yes", action="store_true")

    reset_collection_parser = subparsers.add_parser("reset-collection")
    reset_collection_parser.add_argument("--collection", required=True)
    reset_collection_parser.add_argument("--yes", action="store_true")

    status_parser = subparsers.add_parser("status")
    status_parser.add_argument("--task-id", required=True)

    export_parser = subparsers.add_parser("export")
    export_parser.add_argument("--task-id", required=True)
    export_parser.add_argument("--format", choices=["markdown", "json"], default="markdown")

    smoke_parser = subparsers.add_parser("smoke-milvus")
    smoke_parser.add_argument("--milvus-uri")
    smoke_parser.add_argument("--host")
    smoke_parser.add_argument("--port")
    smoke_parser.add_argument("--collection")
    smoke_parser.add_argument("--model-name")
    smoke_parser.add_argument("--dimension", type=int)
    smoke_parser.add_argument("--keep-collection", action="store_true")

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--golden-set", required=True)
    evaluate_parser.add_argument("--collection", required=True)

    evaluate_chunking_parser = subparsers.add_parser("evaluate-chunking")
    evaluate_chunking_parser.add_argument("--path", required=True)
    evaluate_chunking_parser.add_argument("--golden-set", required=True)
    evaluate_chunking_parser.add_argument("--collection-prefix", required=True)

    demo_parser = subparsers.add_parser("demo")
    demo_parser.add_argument("--path", default="examples/docs")
    demo_parser.add_argument("--golden-set", default="examples/golden_set.yaml")
    demo_parser.add_argument("--collection", default="demo_notes")
    demo_parser.add_argument("--topic", default="LangGraph Agentic RAG")

    subparsers.add_parser("release-info")
    subparsers.add_parser("doctor")

    args = parser.parse_args()
    config = StudioConfig.default()
    if args.command == "ingest":
        studio = ContentStudio(config)
        result = studio.ingest_documents(args.path, args.collection)
    elif args.command == "create":
        studio = ContentStudio(config)
        result = studio.create_article(args.topic, args.collection)
    elif args.command == "smoke-milvus":
        milvus_uri = args.milvus_uri or config.milvus_uri
        if args.host or args.port:
            if not args.host or not args.port:
                parser.error("--host and --port must be provided together")
            milvus_uri = f"http://{args.host}:{args.port}"
        model_name = args.model_name or config.embedding_model_name
        dimension = args.dimension or config.embedding_dimension
        if not milvus_uri:
            parser.error("MILVUS_URI must be set in .env or provided with --milvus-uri")
        if not model_name:
            parser.error("EMBEDDING_MODEL_NAME must be set in .env or provided with --model-name")
        if not dimension:
            parser.error("EMBEDDING_DIMENSION must be set in .env or provided with --dimension")
        result = run_milvus_smoke(
            uri=milvus_uri,
            collection_name=args.collection or config.smoke_collection_name,
            model_name=model_name,
            dimension=dimension,
            cleanup=not args.keep_collection,
        )
    elif args.command == "evaluate-chunking":
        try:
            result = compare_chunking_strategies(
                root_dir=config.root_dir,
                documents_path=args.path,
                golden_set_path=args.golden_set,
                collection_prefix=args.collection_prefix,
            )
        except FileNotFoundError as exc:
            parser.error(str(exc))
    elif args.command == "demo":
        try:
            result = run_local_demo(
                root_dir=config.root_dir,
                docs_path=args.path,
                golden_set_path=args.golden_set,
                collection_name=args.collection,
                topic=args.topic,
            )
        except FileNotFoundError as exc:
            parser.error(str(exc))
    elif args.command == "release-info":
        result = build_release_info()
    elif args.command == "doctor":
        result = build_doctor_report(config)
    else:
        studio = ContentStudio(config)
        if args.command == "collections":
            result = studio.list_collections()
        elif args.command == "drop-collection":
            if not args.yes:
                parser.error("drop-collection requires --yes to confirm deleting a collection")
            result = studio.drop_collection(args.collection)
        elif args.command == "reset-collection":
            if not args.yes:
                parser.error("reset-collection requires --yes to confirm deleting a collection")
            result = studio.reset_collection(args.collection)
        elif args.command == "evaluate":
            try:
                result = run_evaluation_report(studio, args.golden_set, args.collection)
            except FileNotFoundError as exc:
                parser.error(str(exc))
        elif args.command == "status":
            try:
                result = studio.get_status(args.task_id)
            except FileNotFoundError as exc:
                parser.error(str(exc))
        else:
            try:
                result = studio.export_article(args.task_id, args.format)
            except FileNotFoundError as exc:
                parser.error(str(exc))
    if isinstance(result, dict):
        payload = result
    elif hasattr(result, "to_dict"):
        payload = result.to_dict()
    elif isinstance(result, str):
        print(result, end="")
        return
    else:
        payload = studio.to_dict(result)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
