"""Stage 8: Session-based conversational memory with context-aware question rewriting."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.retrievers import BaseRetriever

from src import config
from src.retrieval.rag_chain import build_rag_chain, extract_sources


CONTEXTUALIZE_SYSTEM_PROMPT = (
    "Given a chat history and the latest user question which might reference context "
    "in the chat history, formulate a standalone question that can be understood "
    "without the chat history. Do NOT answer the question — only rewrite it if needed, "
    "otherwise return it unchanged."
)


class SessionHistoryStore:
    """In-memory per-session chat history storing LangChain HumanMessage/AIMessage lists.

    (Avoids deprecated InMemoryChatMessageHistory; easily swappable with Redis/Postgres
    or LangGraph checkpointers in larger multi-server deployments.)
    """

    def __init__(self, max_messages: int = config.MAX_HISTORY_MESSAGES) -> None:
        self._sessions: dict[str, list[BaseMessage]] = {}
        self.max_messages = max_messages

    def get_messages(self, session_id: str) -> list[BaseMessage]:
        messages = self._sessions.get(session_id, [])
        if self.max_messages > 0 and len(messages) > self.max_messages:
            return list(messages[-self.max_messages :])
        return list(messages)

    def add_exchange(self, session_id: str, question: str, answer: str) -> None:
        history = self._sessions.setdefault(session_id, [])
        history.append(HumanMessage(content=question))
        history.append(AIMessage(content=answer))

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def list_sessions(self) -> list[str]:
        return sorted(self._sessions.keys())


class ConversationalRAGChatbot:
    """Combines session chat history, follow-up query rewriting, and our LCEL RAG chain."""

    def __init__(
        self,
        retriever: BaseRetriever,
        llm: BaseChatModel,
        history_store: SessionHistoryStore | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.history_store = history_store or SessionHistoryStore()

        self.rewrite_chain = (
            ChatPromptTemplate.from_messages(
                [
                    ("system", CONTEXTUALIZE_SYSTEM_PROMPT),
                    MessagesPlaceholder(variable_name="chat_history"),
                    ("human", "{question}"),
                ]
            )
            | self.llm
            | StrOutputParser()
        )
        self.rag_chain = build_rag_chain(retriever=self.retriever, llm=self.llm)

    def rewrite_question(self, question: str, chat_history: list[BaseMessage]) -> str:
        """Rewrite a follow-up question into a standalone query when chat history exists."""
        if not chat_history:
            return question
        rewritten = self.rewrite_chain.invoke(
            {"chat_history": chat_history, "question": question}
        ).strip()
        return rewritten or question

    def chat(self, question: str, session_id: str = "default") -> dict:
        """Answer a user question with conversation memory and return sources."""
        chat_history = self.history_store.get_messages(session_id)
        standalone_query = self.rewrite_question(question, chat_history)

        result = self.rag_chain.invoke(
            {
                "question": question,
                "retrieval_query": standalone_query,
                "chat_history": chat_history,
            }
        )

        answer = result["answer"]
        # Do not attach misleading source cards when the LLM honestly found no answer
        if "could not find this information" in answer.lower():
            sources = []
        else:
            sources = extract_sources(result["context"])
        self.history_store.add_exchange(session_id, question, answer)

        return {
            "session_id": session_id,
            "question": question,
            "standalone_query": standalone_query,
            "answer": answer,
            "sources": sources,
        }

    def clear_session(self, session_id: str) -> None:
        self.history_store.clear(session_id)


if __name__ == "__main__":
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
    bot = ConversationalRAGChatbot(retriever=retriever, llm=llm)

    try:
        print("Conversational RAG Chatbot ready! Type 'clear' to reset memory or 'exit' to quit.")
        session_id = "terminal-session"
        while True:
            question = input("\nYou: ").strip()
            if not question:
                continue
            if question.lower() in {"exit", "quit"}:
                break
            if question.lower() == "clear":
                bot.clear_session(session_id)
                print("Chat history cleared.")
                continue

            reply = bot.chat(question, session_id=session_id)
            if reply["standalone_query"] != question:
                print(f"  [Rewritten query for retrieval]: {reply['standalone_query']}")
            print(f"\nBot: {reply['answer']}")
            if reply["sources"]:
                print("Sources:")
                for src in reply["sources"]:
                    print(f"  - {src['file_name']} (page {src['page_number']}, chunk {src['chunk_id']})")
    finally:
        qdrant_client.close()
