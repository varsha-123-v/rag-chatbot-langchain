import uuid
from pathlib import Path
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

from src import config


DEFAULT_QDRANT_PATH = config.QDRANT_PATH
DEFAULT_COLLECTION_NAME = config.QDRANT_COLLECTION_NAME


def get_qdrant_client(
    path: str = DEFAULT_QDRANT_PATH,
    url: str | None = None,
    api_key: str | None = None,
) -> QdrantClient:
    """Create a QdrantClient.

    Uses Qdrant Cloud / server when QDRANT_URL is set, otherwise uses local on-disk storage.
    """
    resolved_url = config.QDRANT_URL if url is None else url.strip()
    resolved_key = config.QDRANT_API_KEY if api_key is None else api_key.strip()

    if resolved_url:
        return QdrantClient(url=resolved_url, api_key=resolved_key or None)

    Path(path).mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=path)


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
) -> None:
    """Create the Qdrant collection if it does not already exist."""
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )
        print(f"Created Qdrant collection '{collection_name}' (dim={vector_size})")


def get_vector_store(
    embeddings: Embeddings,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    path: str = DEFAULT_QDRANT_PATH,
    vector_size: int | None = None,
    client: QdrantClient | None = None,
) -> QdrantVectorStore:
    """Connect LangChain's QdrantVectorStore to our local or cloud Qdrant collection."""
    qdrant_client = client or get_qdrant_client(path=path)

    if not qdrant_client.collection_exists(collection_name):
        if vector_size is None:
            vector_size = len(embeddings.embed_query("dimension check"))
        ensure_collection(qdrant_client, collection_name, vector_size)

    return QdrantVectorStore(
        client=qdrant_client,
        collection_name=collection_name,
        embedding=embeddings,
    )


def _make_chunk_id(doc: Document) -> str:
    """Create a deterministic UUID so re-indexing the same chunk updates instead of duplicating."""
    meta = doc.metadata
    key = f"{meta.get('file_name', 'unknown')}:{meta.get('page_number', 0)}:{meta.get('chunk_id', 0)}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def index_documents(
    documents: list[Document],
    embeddings: Embeddings,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    path: str = DEFAULT_QDRANT_PATH,
    client: QdrantClient | None = None,
) -> QdrantVectorStore:
    """Embed Document chunks and upsert them as Points in Qdrant."""
    if not documents:
        raise ValueError("Cannot index an empty list of documents.")

    vector_store = get_vector_store(
        embeddings=embeddings,
        collection_name=collection_name,
        path=path,
        client=client,
    )
    ids = [_make_chunk_id(doc) for doc in documents]
    vector_store.add_documents(documents=documents, ids=ids)
    print(f"Stored {len(documents)} chunk(s) in Qdrant collection '{collection_name}'.")
    return vector_store


def list_indexed_files(
    client: QdrantClient,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> list[dict]:
    """Return a summary of indexed documents and chunk counts from Qdrant payloads."""
    if not client.collection_exists(collection_name):
        return []

    counts: dict[str, dict] = {}
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            metadata = payload.get("metadata") or {}
            file_name = metadata.get("file_name", "unknown")
            entry = counts.setdefault(
                file_name,
                {"file_name": file_name, "chunks": 0, "pages": set(), "extraction_method": set()},
            )
            entry["chunks"] += 1
            if metadata.get("page_number") is not None:
                entry["pages"].add(metadata["page_number"])
            if metadata.get("extraction_method"):
                entry["extraction_method"].add(metadata["extraction_method"])

        if offset is None:
            break

    return [
        {
            "file_name": entry["file_name"],
            "chunks": entry["chunks"],
            "pages": len(entry["pages"]) if entry["pages"] else 1,
            "extraction_methods": sorted(entry["extraction_method"]),
        }
        for entry in sorted(counts.values(), key=lambda x: x["file_name"].lower())
    ]


if __name__ == "__main__":
    from src.embeddings.embedder import get_embedding_model
    from src.ingestion.loader import load_documents_from_directory
    from src.ingestion.splitter import split_documents

    # Index ALL pages from every supported document in data/
    docs = load_documents_from_directory(config.DATA_DIR, max_pages_per_pdf=None)
    chunks = split_documents(docs, chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    print(f"Prepared {len(chunks)} chunk(s) for Qdrant.")

    embeddings = get_embedding_model()
    store = index_documents(chunks, embeddings)

    try:
        query = input("\nAsk a question to search Qdrant: ").strip()
        if query:
            results = store.similarity_search_with_score(query=query, k=3)
            print("\n--- Top Qdrant Results (higher score = closer meaning) ---")
            for doc, score in results:
                meta = doc.metadata
                print(
                    f"\nScore: {score:.4f} | File: {meta.get('file_name')} "
                    f"| Page: {meta.get('page_number')} | Chunk: {meta.get('chunk_id')}"
                )
                print(doc.page_content[:400])
    finally:
        store.client.close()
