"""Streamlit frontend for the GitHub Repository Chatbot (RAG over source code)."""
import os
import shutil
import tempfile

import streamlit as st
from dotenv import load_dotenv

from repo_loader import clone_repo, extract_zip, load_repo_files, RepoLoadError
from rag import build_index, create_chat_chain, format_sources, MissingAPIKeyError

load_dotenv()

DATA_DIR = "data/current_repo"
INDEX_DIR = "indexes/current_repo"

st.set_page_config(page_title="GitHub Repo Chatbot", page_icon="🤖", layout="wide")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of (role, content, sources)
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chain" not in st.session_state:
    st.session_state.chain = None
if "indexed_repo_name" not in st.session_state:
    st.session_state.indexed_repo_name = None


def reset_repo_dirs() -> None:
    for d in (DATA_DIR, INDEX_DIR):
        if os.path.exists(d):
            shutil.rmtree(d)


def index_repository(source_path: str, label: str) -> None:
    with st.status(f"Indexing {label}...", expanded=True) as status:
        try:
            status.write("Scanning repository files...")
            documents = load_repo_files(source_path)
            status.write(f"Found {len(documents)} supported source files.")

            status.write("Splitting, embedding, and building FAISS index...")
            vectorstore = build_index(documents, INDEX_DIR)

            status.write("Building conversational retrieval chain...")
            chain = create_chat_chain(vectorstore)

            st.session_state.vectorstore = vectorstore
            st.session_state.chain = chain
            st.session_state.indexed_repo_name = label
            st.session_state.chat_history = []

            status.update(label="Indexing complete!", state="complete")
        except MissingAPIKeyError as e:
            status.update(label="Missing API key", state="error")
            st.error(str(e))
        except RepoLoadError as e:
            status.update(label="Repository error", state="error")
            st.error(str(e))
        except Exception as e:
            status.update(label="Unexpected error", state="error")
            st.error(f"Something went wrong: {e}")


# ---------- Sidebar: repository input ----------
with st.sidebar:
    st.title("🤖 Repo Chatbot")
    st.caption("Chat with any codebase using RAG.")

    if not os.environ.get("OPENAI_API_KEY"):
        st.warning("OPENAI_API_KEY not set. Add it to your .env file.")

    st.subheader("1. Load a repository")
    repo_url = st.text_input("GitHub repository URL", placeholder="https://github.com/user/repo")
    uploaded_zip = st.file_uploader("...or upload a ZIP file", type=["zip"])

    if st.button("📚 Index Repository", type="primary", use_container_width=True):
        reset_repo_dirs()
        if repo_url.strip():
            try:
                clone_repo(repo_url.strip(), DATA_DIR)
                index_repository(DATA_DIR, repo_url.strip().rstrip("/").split("/")[-1])
            except RepoLoadError as e:
                st.error(str(e))
        elif uploaded_zip is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tmp:
                tmp.write(uploaded_zip.getvalue())
                tmp_path = tmp.name
            try:
                extract_zip(tmp_path, DATA_DIR)
                index_repository(DATA_DIR, uploaded_zip.name)
            except RepoLoadError as e:
                st.error(str(e))
            finally:
                os.remove(tmp_path)
        else:
            st.error("Provide a GitHub URL or upload a ZIP file first.")

    if st.session_state.indexed_repo_name:
        st.success(f"Indexed: {st.session_state.indexed_repo_name}")

    st.divider()
    st.subheader("Example questions")
    st.caption(
        "- What does this project do?\n"
        "- Explain the architecture.\n"
        "- Where is authentication implemented?\n"
        "- How does the API work?\n"
        "- What are possible bugs?\n"
        "- What security issues do you see?"
    )

# ---------- Main: chat interface ----------
st.header("Chat with your repository")

if st.session_state.chain is None:
    st.info("Index a repository from the sidebar to start chatting.")
else:
    for role, content, sources in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(content)
            if sources:
                with st.expander("📄 Sources"):
                    for s in sources:
                        st.code(s, language=None)

    question = st.chat_input("Ask a question about this repository...")
    if question:
        with st.chat_message("human"):
            st.markdown(question)

        lc_history = [
            ("human" if role == "human" else "ai", content)
            for role, content, _ in st.session_state.chat_history
        ]

        answer, sources = "", []
        with st.chat_message("ai"):
            with st.spinner("Thinking..."):
                try:
                    result = st.session_state.chain.invoke(
                        {"input": question, "chat_history": lc_history}
                    )
                    answer = result["answer"]
                    sources = format_sources(result.get("context", []))
                    st.markdown(answer)
                    if sources:
                        with st.expander("📄 Sources"):
                            for s in sources:
                                st.code(s, language=None)
                except MissingAPIKeyError as e:
                    answer = str(e)
                    st.error(answer)
                except Exception as e:
                    answer = f"Error generating response: {e}"
                    st.error(answer)

        st.session_state.chat_history.append(("human", question, []))
        st.session_state.chat_history.append(("ai", answer, sources))
