import re
from src.ingestion.loader import load_documents_from_directory
from src.ingestion.splitter import split_documents


def main() -> None:
    print("Loading PDFs from 'data/' (first 2 pages per PDF for fast preview)...")
    docs = load_documents_from_directory("data", max_pages_per_pdf=2)
    chunks = split_documents(docs, chunk_size=1000, chunk_overlap=200)

    print(f"\nTotal pages loaded: {len(docs)}")
    print(f"Total chunks created: {len(chunks)}")

    if not chunks:
        print("No chunks extracted. Check if PDFs contain readable text or images.")
        return

    print("\n--- Preview of First 3 Chunks ---")
    for chunk in chunks[:3]:
        meta = chunk.metadata
        print(
            f"\n[Chunk {meta.get('chunk_id')} | File: {meta.get('file_name')} "
            f"| Page: {meta.get('page_number')} | Method: {meta.get('extraction_method')} "
            f"| Chars: {len(chunk.page_content)}]"
        )
        print(chunk.page_content[:400])

    print("\n===========================================")
    print("Ask a question to inspect matching chunks (keyword match - no API credits needed).")
    print("Type 'exit' to quit.")
    print("===========================================")

    while True:
        question = input("\nAsk your question: ").strip()
        if not question or question.lower() in {"exit", "quit"}:
            break

        q_words = set(re.findall(r"\w+", question.lower()))
        scored = []
        for chunk in chunks:
            c_words = set(re.findall(r"\w+", chunk.page_content.lower()))
            overlap = len(q_words & c_words)
            scored.append((overlap, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)

        print("\n--- Top Matching Chunks ---")
        for score, chunk in scored[:3]:
            meta = chunk.metadata
            print(
                f"\nMatched words: {score} | File: {meta.get('file_name')} "
                f"| Page: {meta.get('page_number')} | Chunk: {meta.get('chunk_id')} "
                f"| Method: {meta.get('extraction_method')}"
            )
            print(chunk.page_content[:500])


if __name__ == "__main__":
    main()
