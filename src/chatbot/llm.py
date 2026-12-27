import importlib
import os
from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from src import config

load_dotenv()


def get_chat_model(
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> BaseChatModel:
    """Create and return a LangChain chat model instance.

    Set LLM_PROVIDER in .env to:
      - "openai" (default, uses OPENAI_API_KEY)
      - "gemini" (requires langchain-google-genai + GOOGLE_API_KEY)
      - "groq"   (requires langchain-groq + GROQ_API_KEY)
    """
    selected_provider = (provider or os.getenv("LLM_PROVIDER", config.LLM_PROVIDER)).strip().lower()
    temp = config.LLM_TEMPERATURE if temperature is None else temperature
    tokens = config.LLM_MAX_TOKENS if max_tokens is None else max_tokens

    if selected_provider == "openai":
        from langchain_openai import ChatOpenAI

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY is missing. Add it to your .env file before calling GPT."
            )
        return ChatOpenAI(
            model=model or config.OPENAI_CHAT_MODEL,
            temperature=temp,
            max_tokens=tokens,
        )

    if selected_provider == "gemini":
        try:
            genai_mod = importlib.import_module("langchain_google_genai")
            ChatGoogleGenerativeAI = genai_mod.ChatGoogleGenerativeAI
        except ImportError as exc:
            raise ImportError(
                "Install 'langchain-google-genai' to use LLM_PROVIDER=gemini."
            ) from exc

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GOOGLE_API_KEY is missing. Add it to your .env file before using Gemini."
            )
        return ChatGoogleGenerativeAI(
            model=model or config.GEMINI_CHAT_MODEL,
            temperature=temp,
            max_output_tokens=tokens,
        )

    if selected_provider == "groq":
        try:
            groq_mod = importlib.import_module("langchain_groq")
            ChatGroq = groq_mod.ChatGroq
        except ImportError as exc:
            raise ImportError(
                "Install 'langchain-groq' to use LLM_PROVIDER=groq."
            ) from exc

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY is missing. Add it to your .env file before using Groq."
            )
        return ChatGroq(
            model=model or config.GROQ_CHAT_MODEL,
            temperature=temp,
            max_tokens=tokens,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{selected_provider}'. Use 'openai', 'gemini', or 'groq'."
    )


def demo_basic_messages(llm: BaseChatModel) -> None:
    """Example 1: Direct invocation with SystemMessage and HumanMessage."""
    messages = [
        SystemMessage(content="You are a concise, beginner-friendly LangChain mentor."),
        HumanMessage(content="Explain RAG in 2 simple sentences."),
    ]
    response = llm.invoke(messages)
    print("\n--- Direct Message Response ---")
    print(response.content)
    print("Token usage:", response.response_metadata.get("token_usage"))


def demo_prompt_template(llm: BaseChatModel) -> None:
    """Example 2: Reusable ChatPromptTemplate chained with LCEL (`prompt | llm`)."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a factual assistant. Answer in {style}."),
            ("human", "{question}"),
        ]
    )
    chain = prompt | llm
    response = chain.invoke(
        {
            "style": "one short bullet point",
            "question": "Why is temperature=0 good for a RAG chatbot?",
        }
    )
    print("\n--- Prompt Template Chain Response ---")
    print(response.content)


if __name__ == "__main__":
    chat_llm = get_chat_model(temperature=0.0)
    demo_basic_messages(chat_llm)
    demo_prompt_template(chat_llm)
