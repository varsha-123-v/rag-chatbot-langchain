import math
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


def get_embedding_model(model: str = DEFAULT_EMBEDDING_MODEL) -> OpenAIEmbeddings:
    """Create and return an OpenAI embeddings model instance."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY is missing. Add it to your .env file before running embeddings."
        )

    return OpenAIEmbeddings(model=model)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Measure how similar two vectors are (1.0 = identical meaning, 0.0 = unrelated)."""
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


if __name__ == "__main__":
    embedder = get_embedding_model()

    # 1. Document embeddings (used during ingestion to index many chunks at once)
    documents = [
        "Employees receive 20 paid vacation days per calendar year.",
        "The IT department resets forgotten passwords within 2 business hours.",
        "Our office cafeteria serves vegetarian pasta every Tuesday.",
    ]
    doc_vectors = embedder.embed_documents(documents)

    print(f"Embedded {len(doc_vectors)} documents.")
    print(f"Each vector has {len(doc_vectors[0])} numbers (dimensions).")
    print(f"First 5 numbers of doc 0: {[round(x, 4) for x in doc_vectors[0][:5]]}")

    # 2. Query embedding (used at chat time for one user question)
    query = "How much annual leave do staff get?"
    query_vector = embedder.embed_query(query)

    print(f"\nQuery: '{query}'")
    print("\n--- Similarity Scores (higher = closer meaning) ---")
    for doc_text, doc_vec in zip(documents, doc_vectors):
        score = cosine_similarity(query_vector, doc_vec)
        print(f"Score: {score:.4f} | {doc_text}")
