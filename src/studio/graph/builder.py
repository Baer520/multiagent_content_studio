from __future__ import annotations

import warnings
from typing import Any

from studio.agents import GroundedWriter, build_citation_report, verify_citations
from studio.agents.critic import CriticRouter
from studio.llms import ModelRouter
from studio.mcp import ToolRegistry
from studio.models.schemas import AgenticLoopSummary, ArticleResult, RetrievedChunk
from studio.retrieval import Retriever, grade_context, grade_retrieved_context
from studio.retrieval.query_planner import plan_queries


def run_mvp_graph(
    topic: str,
    collection_name: str,
    retriever: Retriever,
    model_router: ModelRouter | None = None,
    critic_router: CriticRouter | None = None,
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
    critic = critic_router or CriticRouter()
    quality_report, judge_summary = critic.judge(
        article,
        citations,
        retrieved_chunks,
        citation_report,
        context_grade,
    )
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
        judge_summary=judge_summary,
    )


def run_agentic_graph(
    topic: str,
    collection_name: str,
    retriever: Retriever,
    model_router: ModelRouter | None = None,
    critic_router: CriticRouter | None = None,
    max_iterations: int = 2,
    tool_registry: ToolRegistry | None = None,
) -> ArticleResult:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The default value of `allowed_objects` will change in a future version.*",
            category=Warning,
        )
        from langgraph.graph import END, StateGraph

    router = model_router or ModelRouter()
    workflow = StateGraph(dict)
    workflow.add_node("plan_queries", _plan_queries_node)
    workflow.add_node("retrieve", lambda state: _retrieve_node(state, retriever))
    workflow.add_node("grade_context", _grade_context_node)
    workflow.add_node("write", lambda state: _write_node(state, router))
    critic = critic_router or CriticRouter()
    workflow.add_node("verify_and_score", lambda state: _verify_and_score_node(state, critic, tool_registry))
    workflow.set_entry_point("plan_queries")
    workflow.add_edge("plan_queries", "retrieve")
    workflow.add_edge("retrieve", "grade_context")
    workflow.add_conditional_edges(
        "grade_context",
        _route_after_grade,
        {
            "plan_queries": "plan_queries",
            "write": "write",
        },
    )
    workflow.add_edge("write", "verify_and_score")
    workflow.add_edge("verify_and_score", END)
    app = workflow.compile()
    final_state = app.invoke(
        {
            "topic": topic,
            "collection_name": collection_name,
            "iteration_count": 0,
            "max_iterations": max(max_iterations, 1),
            "planned_queries": [],
            "attempted_queries": [],
            "retrieved_chunks": [],
            "route_decisions": [],
            "stop_reason": None,
            "needs_more_retrieval": False,
            "tool_calls": [],
        }
    )
    return final_state["result"]


def _plan_queries_node(state: dict[str, Any]) -> dict[str, Any]:
    queries = plan_queries(
        str(state["topic"]),
        previous_queries=list(state.get("attempted_queries", [])),
        missing_terms=list(state.get("missing_terms", [])),
        iteration=int(state.get("iteration_count", 0)),
    )
    return {
        **state,
        "planned_queries": queries,
        "route_decisions": [*state.get("route_decisions", []), f"plan:{len(queries)}"],
    }


def _retrieve_node(state: dict[str, Any], retriever: Retriever) -> dict[str, Any]:
    retrieved = list(state.get("retrieved_chunks", []))
    attempted = list(state.get("attempted_queries", []))
    for query in state.get("planned_queries", []):
        retrieved.extend(retriever.retrieve(str(state["collection_name"]), str(query)))
        attempted.append(str(query))
    deduped = _dedupe_chunks(retrieved)
    iteration_count = int(state.get("iteration_count", 0)) + 1
    return {
        **state,
        "retrieved_chunks": deduped,
        "attempted_queries": attempted,
        "iteration_count": iteration_count,
        "rerank_summary": getattr(retriever, "last_rerank_summary", None),
        "route_decisions": [*state.get("route_decisions", []), f"retrieve:{len(deduped)}"],
    }


def _grade_context_node(state: dict[str, Any]) -> dict[str, Any]:
    context_grade = grade_retrieved_context(
        str(state["topic"]),
        list(state.get("retrieved_chunks", [])),
        expected_terms=list(state.get("missing_terms", [])) or None,
    )
    max_iterations = int(state.get("max_iterations", 1))
    iteration_count = int(state.get("iteration_count", 0))
    should_retry = context_grade.needs_more_context and iteration_count < max_iterations
    stop_reason = None
    if not context_grade.needs_more_context:
        stop_reason = "context_sufficient"
    elif iteration_count >= max_iterations:
        stop_reason = "max_iterations"
    return {
        **state,
        "context_grade": context_grade,
        "missing_terms": context_grade.missing_terms,
        "needs_more_retrieval": should_retry,
        "stop_reason": stop_reason,
        "route_decisions": [
            *state.get("route_decisions", []),
            "grade:retry" if should_retry else f"grade:{stop_reason}",
        ],
    }


def _route_after_grade(state: dict[str, Any]) -> str:
    return "plan_queries" if state.get("needs_more_retrieval") else "write"


def _write_node(state: dict[str, Any], router: ModelRouter) -> dict[str, Any]:
    writer = GroundedWriter(router)
    article, citations = writer.write(str(state["topic"]), list(state.get("retrieved_chunks", [])))
    return {
        **state,
        "article": article,
        "citations": citations,
        "model_call": getattr(router, "last_call", None),
    }


def _verify_and_score_node(
    state: dict[str, Any],
    critic: CriticRouter,
    tool_registry: ToolRegistry | None,
) -> dict[str, Any]:
    retrieved_chunks = list(state.get("retrieved_chunks", []))
    citations = list(state.get("citations", []))
    article = str(state.get("article", ""))
    citation_passed = verify_citations(citations, retrieved_chunks)
    citation_report = build_citation_report(citations, retrieved_chunks)
    context_grade = grade_context(str(state["topic"]), retrieved_chunks, citations)
    quality_report, judge_summary = critic.judge(
        article,
        citations,
        retrieved_chunks,
        citation_report,
        context_grade,
    )
    tool_calls = _resolve_source_metadata(citations, retrieved_chunks, tool_registry)
    model_call = state.get("model_call")
    summary = AgenticLoopSummary(
        iterations=int(state.get("iteration_count", 0)),
        query_count=len(state.get("attempted_queries", [])),
        retrieved_count=len(retrieved_chunks),
        needs_more_retrieval=bool(state.get("needs_more_retrieval", False)),
        stop_reason=str(state.get("stop_reason") or "completed"),
        route_decisions=[
            *state.get("route_decisions", []),
            *([f"tool:resolve_source_metadata:{len(tool_calls)}"] if tool_calls else []),
        ],
    )
    result = ArticleResult(
        article=article,
        citations=citations,
        retrieved_chunks=retrieved_chunks,
        citation_passed=citation_passed,
        model_calls=[model_call] if model_call is not None else [],
        fallback_reason=getattr(model_call, "error_summary", None) if model_call else None,
        citation_report=citation_report,
        context_grade=context_grade,
        quality_report=quality_report,
        rerank_summary=state.get("rerank_summary"),
        agentic_loop_summary=summary,
        judge_summary=judge_summary,
        tool_calls=tool_calls,
    )
    return {**state, "result": result}


def _dedupe_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    by_id: dict[str, RetrievedChunk] = {}
    order: list[str] = []
    for chunk in chunks:
        if chunk.chunk_id not in by_id:
            by_id[chunk.chunk_id] = chunk
            order.append(chunk.chunk_id)
            continue
        if chunk.score > by_id[chunk.chunk_id].score:
            by_id[chunk.chunk_id] = chunk
    return [by_id[chunk_id] for chunk_id in order]


def _resolve_source_metadata(
    citations: list,
    chunks: list[RetrievedChunk],
    tool_registry: ToolRegistry | None,
):
    if tool_registry is None:
        return []
    chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    tool = tool_registry.get("resolve_source_metadata")
    return [
        tool.resolve(citation, chunk_by_id.get(citation.chunk_id))
        for citation in citations
    ]
