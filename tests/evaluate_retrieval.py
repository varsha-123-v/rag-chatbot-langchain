"""Stage 10: Baseline retrieval accuracy & latency evaluation against persisted Qdrant."""

import os
import time
from src import config
from src.embeddings.embedder import get_embedding_model
from src.vectorstore.qdrant_store import get_qdrant_client, get_vector_store

# Avoid HuggingFace Hub update-check retries when running with a cached local model
os.environ.setdefault("HF_HUB_OFFLINE", "1")

EVAL_CASES = [
    {
        "question": "what is Bsp Scrip code",
        "expected_file": "annual_report.pdf",
        "expected_keyword": "540005",
    },
    {
        "question": "how many paid vacation days do employees get?",
        "expected_file": "sample_policy.txt",
        "expected_keyword": "20 paid vacation days",
    },
    {
        "question": "what is HAL whistle blower policy?",
        "expected_file": "hal_documents.pdf",
        "expected_keyword": "Whistle Blower",
    },
]


def evaluate_retrieval(k: int = 3) -> None:
    embeddings = get_embedding_model()
    client = get_qdrant_client(path=config.QDRANT_PATH)
    try:
        if not client.collection_exists(config.QDRANT_COLLECTION_NAME):
            print("Qdrant collection not found. Run: python -m src.vectorstore.qdrant_store")
            return

        store = get_vector_store(
            embeddings=embeddings,
            collection_name=config.QDRANT_COLLECTION_NAME,
            client=client,
        )

        file_hits = 0
        keyword_hits = 0
        top1_hits = 0
        latencies_ms = []

        print(f"=== Retrieval Evaluation (top_k={k}, collection='{config.QDRANT_COLLECTION_NAME}') ===\n")

        for case in EVAL_CASES:
            start = time.perf_counter()
            results = store.similarity_search_with_score(case["question"], k=k)
            elapsed_ms = (time.perf_counter() - start) * 1000
            latencies_ms.append(elapsed_ms)

            files = [doc.metadata.get("file_name") for doc, _ in results]
            combined_text = "\n".join(doc.page_content for doc, _ in results).lower()

            f_hit = case["expected_file"] in files
            k_hit = case["expected_keyword"].lower() in combined_text
            t1_hit = bool(files) and files[0] == case["expected_file"]

            file_hits += int(f_hit)
            keyword_hits += int(k_hit)
            top1_hits += int(t1_hit)

            top_score = results[0][1] if results else 0.0
            print(f"Q: {case['question']}")
            print(
                f"   Top-1: {files[0] if files else 'NONE'} (score={top_score:.4f}) | "
                f"File hit@{k}: {f_hit} | Keyword hit@{k}: {k_hit} | Latency: {elapsed_ms:.1f} ms"
            )

        total = len(EVAL_CASES)
        avg_latency = sum(latencies_ms) / total if total else 0.0
        print("\n=== Baseline Summary ===")
        print(f"Top-1 File Accuracy : {top1_hits}/{total} ({top1_hits / total * 100:.0f}%)")
        print(f"File Hit@{k}          : {file_hits}/{total} ({file_hits / total * 100:.0f}%)")
        print(f"Keyword Hit@{k}       : {keyword_hits}/{total} ({keyword_hits / total * 100:.0f}%)")
        print(f"Average Latency     : {avg_latency:.1f} ms")
    finally:
        client.close()


if __name__ == "__main__":
    evaluate_retrieval(k=3)
