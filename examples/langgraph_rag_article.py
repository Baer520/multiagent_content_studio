from studio.studio import ContentStudio


def main() -> None:
    studio = ContentStudio()
    ingest_report = studio.ingest_documents("examples/docs", "langgraph_notes")
    print(ingest_report)
    result = studio.create_article("LangGraph Agentic RAG", "langgraph_notes")
    print(result.article)


if __name__ == "__main__":
    main()

