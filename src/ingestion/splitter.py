from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split Document objects into smaller overlapping chunks."""
    if not documents:
        return []

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True,
    )

    chunks = text_splitter.split_documents(documents)

    # Add a sequential chunk_id inside each chunk's metadata for debugging & citations
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = idx

    return chunks


if __name__ == "__main__":
    from src.ingestion.loader import load_documents_from_directory

    docs = load_documents_from_directory("data", max_pages_per_pdf=None)
    print(f"\nLoaded {len(docs)} page-level Document(s).")

    # Experiment with different chunk sizes and compare!
    configs = [(500, 50), (1000, 200), (1500, 150)]

    for size, overlap in configs:
        chunks = split_documents(docs, chunk_size=size, chunk_overlap=overlap)
        avg_len = sum(len(c.page_content) for c in chunks) / len(chunks) if chunks else 0
        print(
            f"chunk_size={size:<4} | overlap={overlap:<3} "
            f"-> {len(chunks):<4} chunks | avg length: {avg_len:.0f} chars"
        )

    # Preview two consecutive chunks from our default config (1000 / 200)
    default_chunks = split_documents(docs, chunk_size=1000, chunk_overlap=200)
    if len(default_chunks) >= 2:
        print("\n--- Chunk 0 ---")
        print("Metadata:", default_chunks[0].metadata)
        print(default_chunks[0].page_content[:250], "...")
        print("\n--- Chunk 1 ---")
        print("Metadata:", default_chunks[1].metadata)
        print(default_chunks[1].page_content[:250], "...")
