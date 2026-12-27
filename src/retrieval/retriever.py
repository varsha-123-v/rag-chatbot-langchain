from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

from src.vectorstore.qdrant_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_QDRANT_PATH,
    get_vector_store,
)


def build_retriever(
    embeddings: Embeddings,
    search_type: str = "similarity",
    k: int = 4,
    score_threshold: float | None = None,
    file_name_filter: str | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    path: str = DEFAULT_QDRANT_PATH,
    client: QdrantClient | None = None,
) -> tuple[BaseRetriever, QdrantClient]:
    """Create a LangChain Retriever backed by our persisted Qdrant collection.

    Pass a shared QdrantClient in FastAPI to avoid local file-lock conflicts.
    """
    vector_store = get_vector_store(
        embeddings=embeddings,
        collection_name=collection_name,
        path=path,
        client=client,
    )

    search_kwargs: dict = {"k": k}

    if search_type == "mmr":
        search_kwargs["fetch_k"] = max(k * 3, 10)
        search_kwargs["lambda_mult"] = 0.5
    elif search_type == "similarity_score_threshold":
        search_kwargs["score_threshold"] = score_threshold if score_threshold is not None else 0.25

    if file_name_filter:
        search_kwargs["filter"] = qdrant_models.Filter(
            must=[
                qdrant_models.FieldCondition(
                    key="metadata.file_name",
                    match=qdrant_models.MatchValue(value=file_name_filter),
                )
            ]
        )

    retriever = vector_store.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs,
    )
    return retriever, vector_store.client


def format_documents_with_sources(documents: list[Document]) -> str:
    """Format retrieved chunks into a clean context block with source labels for the LLM."""
    if not documents:
        return "No relevant documents found."

    formatted_parts = []
    for idx, doc in enumerate(documents, start=1):
        meta = doc.metadata
        source = meta.get("file_name", "unknown")
        page = meta.get("page_number", "?")
        chunk_id = meta.get("chunk_id", "?")
        formatted_parts.append(
            f"[Source {idx}: {source}, Page {page}, Chunk {chunk_id}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted_parts)


if __name__ == "__main__":
    from src.embeddings.embedder import get_embedding_model

    embeddings = get_embedding_model()
    retriever, qdrant_client = build_retriever(embeddings=embeddings, search_type="similarity", k=3)
    try:
        while True:
            query = input("\nAsk Qdrant Retriever (or 'exit'): ").strip()
            if not query or query.lower() in {"exit", "quit"}:
                break

            docs = retriever.invoke(query)
            print(f"\nRetrieved {len(docs)} chunk(s):")
            print(format_documents_with_sources(docs))
    finally:
        qdrant_client.close()
