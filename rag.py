"""RAG pipeline: chunking, embeddings, FAISS indexing, and the conversational chain.

To swap LLM providers, edit only get_llm() and get_embeddings() below.
"""
import os
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

EXTENSION_LANGUAGE_MAP = {
    ".py": Language.PYTHON,
    ".js": Language.JS,
    ".jsx": Language.JS,
    ".ts": Language.TS,
    ".tsx": Language.TS,
    ".java": Language.JAVA,
    ".html": Language.HTML,
    ".md": Language.MARKDOWN,
}


class MissingAPIKeyError(Exception):
    """Raised when the OpenAI API key is not configured."""


def _check_api_key() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        raise MissingAPIKeyError(
            "OPENAI_API_KEY is not set. Add it to your .env file or environment."
        )


def get_embeddings() -> OpenAIEmbeddings:
    """Embedding model. Swap this to change embedding provider."""
    _check_api_key()
    return OpenAIEmbeddings(model="text-embedding-3-small")


def get_llm(model: str = "gpt-4o-mini", temperature: float = 0.2) -> ChatOpenAI:
    """Chat LLM. Swap this to use a different provider (e.g. ChatAnthropic)."""
    _check_api_key()
    return ChatOpenAI(model=model, temperature=temperature)


def split_documents(documents: List[Document]) -> List[Document]:
    """Split documents using language-aware splitters where a mapping exists,
    falling back to a generic recursive splitter otherwise."""
    chunks: List[Document] = []
    generic_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

    by_extension: dict = {}
    for doc in documents:
        ext = doc.metadata.get("extension", "")
        by_extension.setdefault(ext, []).append(doc)

    for ext, docs in by_extension.items():
        language = EXTENSION_LANGUAGE_MAP.get(ext)
        if language:
            splitter = RecursiveCharacterTextSplitter.from_language(
                language=language, chunk_size=1000, chunk_overlap=150
            )
        else:
            splitter = generic_splitter
        chunks.extend(splitter.split_documents(docs))

    return chunks


def build_index(documents: List[Document], index_path: str) -> FAISS:
    """Chunk documents, embed them, build a FAISS index, and persist it to disk."""
    chunks = split_documents(documents)
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    os.makedirs(index_path, exist_ok=True)
    vectorstore.save_local(index_path)
    return vectorstore


def load_index(index_path: str) -> FAISS:
    """Reload a previously saved FAISS index from disk."""
    embeddings = get_embeddings()
    return FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)


def create_chat_chain(vectorstore: FAISS):
    """Build a history-aware retrieval chain that answers questions about the codebase."""
    llm = get_llm()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

    contextualize_prompt = ChatPromptTemplate.from_messages([
        ("system", "Given the chat history and the latest user question, rewrite it as a "
                   "standalone question. Do not answer it, just reformulate if needed, "
                   "otherwise return it as is."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_prompt)

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are an expert software engineer helping a developer understand a codebase. "
         "Use the retrieved code snippets below to answer the question clearly and precisely. "
         "Reference specific file names when relevant. If the answer isn't in the provided "
         "context, say so instead of guessing.\n\nContext:\n{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)

    return create_retrieval_chain(history_aware_retriever, question_answer_chain)


def format_sources(context_docs: List[Document]) -> List[str]:
    """Return a de-duplicated list of source file labels for display in the UI."""
    seen = set()
    labels = []
    for doc in context_docs:
        source = doc.metadata.get("source", "unknown")
        if source not in seen:
            seen.add(source)
            labels.append(source)
    return labels
