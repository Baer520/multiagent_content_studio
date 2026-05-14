import contextlib
import io
import json
import unittest
from unittest.mock import patch

from studio.smoke import run_milvus_smoke


class TinyEmbeddingModel:
    dimension = 3
    model_name = "tiny-bge"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [
            float(text.lower().count("milvus")),
            float(text.lower().count("langgraph")),
            float(len(text)),
        ]


class FakeMilvusClient:
    def __init__(self):
        self.collections: dict[str, dict[str, object]] = {}
        self.dropped = []

    def has_collection(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def create_collection(self, **kwargs):
        self.collections[kwargs["collection_name"]] = {"rows": [], "schema": kwargs}

    def insert(self, collection_name: str, data: list[dict[str, object]]):
        self.collections[collection_name]["rows"].extend(data)

    def flush(self, collection_name: str):
        return None

    def search(self, **kwargs):
        rows = self.collections[kwargs["collection_name"]]["rows"]
        query_vector = kwargs["data"][0]

        def score(row):
            return sum(left * right for left, right in zip(query_vector, row["embedding"]))

        ranked = sorted(rows, key=score, reverse=True)[: kwargs["limit"]]
        return [[{"distance": score(row), "entity": row} for row in ranked]]

    def list_collections(self) -> list[str]:
        return sorted(self.collections)

    def get_collection_stats(self, collection_name: str) -> dict[str, object]:
        return {"row_count": len(self.collections[collection_name]["rows"])}

    def drop_collection(self, collection_name: str):
        self.dropped.append(collection_name)
        self.collections.pop(collection_name, None)


class MilvusSmokeTests(unittest.TestCase):
    def test_run_milvus_smoke_reports_success_and_cleans_collection(self):
        client = FakeMilvusClient()

        report = run_milvus_smoke(
            uri="http://localhost:19530",
            collection_name="phase2_smoke",
            model_name="tiny-bge",
            dimension=3,
            embedding_model=TinyEmbeddingModel(),
            client=client,
            cleanup=True,
        )

        self.assertTrue(report.passed, report.failure_reason)
        self.assertEqual(report.collection_name, "phase2_smoke")
        self.assertEqual(report.chunk_count, 2)
        self.assertEqual(report.top_hit_chunk_id, "smoke_milvus")
        self.assertEqual(report.embedding_model, "tiny-bge")
        self.assertEqual(report.embedding_dimension, 3)
        self.assertEqual(client.dropped, ["phase2_smoke"])

    def test_smoke_milvus_cli_prints_json_report(self):
        from studio.main import main

        report = {
            "passed": True,
            "collection_name": "phase2_smoke",
            "chunk_count": 2,
            "top_hit_chunk_id": "smoke_milvus",
        }
        stdout = io.StringIO()
        with patch("studio.main.run_milvus_smoke", return_value=report):
            with patch(
                "sys.argv",
                [
                    "studio",
                    "smoke-milvus",
                    "--host",
                    "localhost",
                    "--port",
                    "19530",
                    "--model-name",
                    "BAAI/bge-small-zh-v1.5",
                    "--dimension",
                    "512",
                ],
            ):
                with contextlib.redirect_stdout(stdout):
                    main()

        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["passed"], True)
        self.assertEqual(payload["top_hit_chunk_id"], "smoke_milvus")

    def test_smoke_milvus_cli_uses_env_config_by_default(self):
        from studio.main import main

        stdout = io.StringIO()
        with patch(
            "studio.main.StudioConfig.default",
            return_value=type(
                "Config",
                (),
                {
                    "milvus_uri": "http://milvus.example:19530",
                    "smoke_collection_name": "env_smoke",
                    "embedding_model_name": "BAAI/bge-base-zh-v1.5",
                    "embedding_dimension": 768,
                },
            )(),
        ):
            with patch("studio.main.run_milvus_smoke", return_value={"passed": True}) as smoke:
                with patch("sys.argv", ["studio", "smoke-milvus"]):
                    with contextlib.redirect_stdout(stdout):
                        main()

        smoke.assert_called_once_with(
            uri="http://milvus.example:19530",
            collection_name="env_smoke",
            model_name="BAAI/bge-base-zh-v1.5",
            dimension=768,
            cleanup=True,
        )

    def test_smoke_milvus_cli_flags_override_env_config(self):
        from studio.main import main

        with patch(
            "studio.main.StudioConfig.default",
            return_value=type(
                "Config",
                (),
                {
                    "milvus_uri": "http://milvus.example:19530",
                    "smoke_collection_name": "env_smoke",
                    "embedding_model_name": "BAAI/bge-base-zh-v1.5",
                    "embedding_dimension": 768,
                },
            )(),
        ):
            with patch("studio.main.run_milvus_smoke", return_value={"passed": True}) as smoke:
                with patch(
                    "sys.argv",
                    [
                        "studio",
                        "smoke-milvus",
                        "--milvus-uri",
                        "http://override:19530",
                        "--collection",
                        "override_smoke",
                        "--model-name",
                        "BAAI/bge-small-zh-v1.5",
                        "--dimension",
                        "512",
                    ],
                ):
                    with contextlib.redirect_stdout(io.StringIO()):
                        main()

        smoke.assert_called_once_with(
            uri="http://override:19530",
            collection_name="override_smoke",
            model_name="BAAI/bge-small-zh-v1.5",
            dimension=512,
            cleanup=True,
        )


if __name__ == "__main__":
    unittest.main()
