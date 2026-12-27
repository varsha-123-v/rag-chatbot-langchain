from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

from src.retrieval.retriever import format_documents_with_sources


NOT_FOUND_MESSAGE = "I could not find this information in the provided documents."

RAG_SYSTEM_PROMPT = """You are a precise, factual assistant answering questions from a knowledge base.

Rules:
1. Answer ONLY using the provided Context below (and conversation history for follow-up understanding).
2. Give ONLY the exact, relevant answer requested — be direct and concise (1 to 3 sentences, or bullet points if listing items). Do NOT repeat whole unrelated paragraphs from the context.
3. If the answer is not present in the Context (for example, only a link or heading is mentioned without the actual details), reply exactly: "I could not find this information in the provided documents."
4. Do NOT guess or invent facts.
5. Briefly cite only the source file name and page number that directly supports your answer.

Context:
{context}"""


def build_rag_chain(retriever: BaseRetriever, llm: BaseChatModel):
    """Build an LCEL RAG chain returning both the generated answer and source Documents."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", RAG_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{question}"),
        ]
    )

    answer_chain = (
        RunnablePassthrough.assign(
            context=lambda inputs: format_documents_with_sources(inputs["context"])
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    rag_chain = RunnableParallel(
        {
            "context": lambda inputs: retriever.invoke(inputs["retrieval_query"]),
            "question": lambda inputs: inputs["question"],
            "chat_history": lambda inputs: inputs.get("chat_history", []),
        }
    ).assign(answer=answer_chain)

    return rag_chain


def ask_rag(rag_chain, question: str) -> dict:
    """Convenience helper for single-turn RAG invocation."""
    return rag_chain.invoke(
        {
            "question": question,
            "retrieval_query": question,
            "chat_history": [],
        }
    )


def extract_sources(documents: list[Document]) -> list[dict]:
    """Return clean, deduplicated JSON-friendly source references."""
    sources = []
    seen = set()
    for doc in documents:
        meta = doc.metadata
        file_name = meta.get("file_name", "unknown")
        page = meta.get("page_number")
        chunk_id = meta.get("chunk_id")
        key = (file_name, page, chunk_id)
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "file_name": file_name,
                "page_number": page,
                "chunk_id": chunk_id,
                "extraction_method": meta.get("extraction_method"),
                "snippet": doc.page_content[:260].strip(),
            }
        )
    return sources


if __name__ == "__main__":
    from src import config
    from src.chatbot.llm import get_chat_model
    from src.embeddings.embedder import get_embedding_model
    from src.retrieval.retriever import build_retriever

    embeddings = get_embedding_model()
    retriever, qdrant_client = build_retriever(
        embeddings=embeddings,
        search_type=config.RETRIEVER_SEARCH_TYPE,
        k=config.RETRIEVER_K,
        score_threshold=config.RETRIEVER_SCORE_THRESHOLD,
    )
    llm = get_chat_model(temperature=0.0)
    rag_chain = build_rag_chain(retriever=retriever, llm=llm)

    try:
        while True:
            question = input("\nAsk RAG Chatbot (or 'exit'): ").strip()
            if not question or question.lower() in {"exit", "quit"}:
                break

            result = ask_rag(rag_chain, question)
            print("\n--- Answer ---")
            print(result["answer"])
            print("\n--- Sources ---")
            for src in extract_sources(result["context"]):
                print(f"- {src['file_name']} (page {src['page_number']}, chunk {src['chunk_id']})")
    finally:
        qdrant_client.close()
