from __future__ import annotations


def plan_queries(
    topic: str,
    previous_queries: list[str] | None = None,
    missing_terms: list[str] | None = None,
    iteration: int = 0,
) -> list[str]:
    previous = {query.strip().lower() for query in previous_queries or [] if query.strip()}
    candidates = [topic.strip()]
    if iteration > 0:
        candidates.extend([f"{topic.strip()} {term}".strip() for term in missing_terms or []])
        candidates.append(f"{topic.strip()} context")
        candidates.append(f"{topic.strip()} evidence")

    queries: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        normalized = candidate.strip()
        key = normalized.lower()
        if normalized and key not in previous and key not in seen:
            queries.append(normalized)
            seen.add(key)
    if not queries and topic.strip():
        queries.append(f"{topic.strip()} retry {iteration}")
    return queries
