from __future__ import annotations

from studio.agents import GroundedWriter, build_citation_report, verify_citations
from studio.agents.critic import build_quality_report
from studio.llms import ModelRouter
from studio.models.schemas import ArticleResult
from studio.retrieval import Retriever, grade_context
from studio.retrieval.query_planner import plan_queries


def run_mvp_graph(
    topic: str,
    collection_name: str,
    retriever: Retriever,
    model_router: ModelRouter | None = None,
) -> ArticleResult:
    queries = plan_queries(topic)
    retrieved_chunks = []
    for query in queries:
        retrieved_chunks.extend(retriever.retrieve(collection_name, query))
    rerank_summary = getattr(retriever, "last_rerank_summary", None)

    router = model_router or ModelRouter()
    writer = GroundedWriter(router)
    article, citations = writer.write(topic, retrieved_chunks)
    citation_passed = verify_citations(citations, retrieved_chunks)
    citation_report = build_citation_report(citations, retrieved_chunks)
    context_grade = grade_context(topic, retrieved_chunks, citations)
    quality_report = build_quality_report(citation_report, context_grade, article)
    model_call = getattr(router, "last_call", None)
    return ArticleResult(
        article=article,
        citations=citations,
        retrieved_chunks=retrieved_chunks,
        citation_passed=citation_passed,
        model_calls=[model_call] if model_call is not None else [],
        fallback_reason=getattr(model_call, "error_summary", None) if model_call else None,
        citation_report=citation_report,
        context_grade=context_grade,
        quality_report=quality_report,
        rerank_summary=rerank_summary,
    )
