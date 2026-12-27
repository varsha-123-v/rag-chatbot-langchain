"""Stage 10: Unit & API integration tests for the RAG chatbot pipeline."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.retrievers import BaseRetriever
from qdrant_client import QdrantClient

from src.chatbot.memory import ConversationalRAGChatbot, SessionHistoryStore
from src.ingestion.loader import load_single_file
from src.ingestion.splitter import split_documents
from src.retrieval.rag_chain import ask_rag, build_rag_chain, extract_sources
from src.retrieval.retriever import format_documents_with_sources
from src.vectorstore.qdrant_store import _make_chunk_id, index_documents, list_indexed_files


class DeterministicFakeEmbeddings(Embeddings):
    """Tiny offline embedding model for fast unit testing (no downloads, no API cost)."""

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        return [
            1.0 if ("bse" in lowered or "scrip" in lowered or "540005" in lowered) else 0.0,
            1.0 if ("vacation" in lowered or "leave" in lowered or "pto" in lowered) else 0.0,
            1.0 if ("password" in lowered or "it" in lowered or "mfa" in lowered) else 0.0,
            0.1,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class StaticRetriever(BaseRetriever):
    docs: list[Document]

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[Document]:
        return self.docs


class TestRAGPipeline(unittest.TestCase):
    def test_load_single_text_file_and_metadata(self):
        with TemporaryDirectory() as tmp:
            sample = Path(tmp) / "policy.txt"
            sample.write_text("Employees receive 20 paid vacation days.", encoding="utf-8")
            docs = load_single_file(sample)
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0].metadata["file_name"], "policy.txt")
            self.assertEqual(docs[0].metadata["extraction_method"], "text")

    def test_empty_file_raises_value_error(self):
        with TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty.pdf"
            empty.write_bytes(b"")
            with self.assertRaises(ValueError):
                load_single_file(empty)

    def test_splitter_preserves_metadata_and_overlap(self):
        text = "\n\n".join([f"Paragraph {i}: " + ("word " * 40) for i in range(6)])
        docs = [Document(page_content=text, metadata={"file_name": "test.pdf", "page_number": 3})]
        chunks = split_documents(docs, chunk_size=300, chunk_overlap=50)
        self.assertGreater(len(chunks), 2)
        for idx, chunk in enumerate(chunks):
            self.assertEqual(chunk.metadata["file_name"], "test.pdf")
            self.assertEqual(chunk.metadata["page_number"], 3)
            self.assertEqual(chunk.metadata["chunk_id"], idx)
            self.assertIn("start_index", chunk.metadata)

    def test_splitter_rejects_invalid_overlap(self):
        docs = [Document(page_content="hello world")]
        with self.assertRaises(ValueError):
            split_documents(docs, chunk_size=100, chunk_overlap=100)

    def test_qdrant_indexing_deduplication_and_listing(self):
        embeddings = DeterministicFakeEmbeddings()
        client = QdrantClient(":memory:")
        try:
            docs = [
                Document(
                    page_content="BSE Scrip Code: 540005",
                    metadata={"file_name": "annual_report.pdf", "page_number": 1, "chunk_id": 0, "extraction_method": "ocr"},
                ),
                Document(
                    page_content="Employees get 20 paid vacation days.",
                    metadata={"file_name": "policy.txt", "page_number": 1, "chunk_id": 0, "extraction_method": "text"},
                ),
            ]
            # Index twice — deterministic IDs must prevent duplicates
            store = index_documents(docs, embeddings, collection_name="test_col", client=client)
            index_documents(docs, embeddings, collection_name="test_col", client=client)

            self.assertEqual(client.count(collection_name="test_col", exact=True).count, 2)
            self.assertEqual(_make_chunk_id(docs[0]), _make_chunk_id(docs[0]))

            results = store.similarity_search("what is Bsp Scrip code", k=1)
            self.assertEqual(results[0].metadata["file_name"], "annual_report.pdf")

            files = list_indexed_files(client, collection_name="test_col")
            self.assertEqual(len(files), 2)
        finally:
            client.close()

    def test_rag_chain_returns_answer_and_sources(self):
        docs = [
            Document(
                page_content="BSE Scrip Code: 540005",
                metadata={"file_name": "annual_report.pdf", "page_number": 1, "chunk_id": 0, "extraction_method": "ocr"},
            )
        ]
        retriever = StaticRetriever(docs=docs)
        fake_llm = GenericFakeChatModel(
            messages=iter([AIMessage(content="The BSE Scrip Code is 540005.")])
        )
        chain = build_rag_chain(retriever=retriever, llm=fake_llm)
        result = ask_rag(chain, "What is the BSE Scrip Code?")

        self.assertIn("540005", result["answer"])
        sources = extract_sources(result["context"])
        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["file_name"], "annual_report.pdf")
        self.assertIn("[Source 1: annual_report.pdf, Page 1, Chunk 0]", format_documents_with_sources(docs))

    def test_conversational_memory_rewrites_and_persists(self):
        docs = [
            Document(
                page_content="Employees get 20 paid vacation days.",
                metadata={"file_name": "policy.txt", "page_number": 1, "chunk_id": 0},
            )
        ]
        retriever = StaticRetriever(docs=docs)
        fake_llm = GenericFakeChatModel(
            messages=iter(
                [
                    AIMessage(content="You get 20 paid vacation days."),
                    AIMessage(content="Can unused paid vacation days be carried forward?"),
                    AIMessage(content="I could not find this information in the provided documents."),
                ]
            )
        )
        store = SessionHistoryStore(max_messages=6)
        bot = ConversationalRAGChatbot(retriever=retriever, llm=fake_llm, history_store=store)

        first = bot.chat("How many vacation days do I get?", session_id="s1")
        self.assertEqual(first["standalone_query"], "How many vacation days do I get?")

        second = bot.chat("Can I carry them forward?", session_id="s1")
        self.assertEqual(second["standalone_query"], "Can unused paid vacation days be carried forward?")
        self.assertEqual(len(store.get_messages("s1")), 4)

        bot.clear_session("s1")
        self.assertEqual(len(store.get_messages("s1")), 0)


if __name__ == "__main__":
    unittest.main()
