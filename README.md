# GitHub Repository Chatbot

Chat with any codebase in plain English. Upload a GitHub repo URL or a ZIP file, and this app indexes the source code with FAISS + OpenAI embeddings, then answers your questions using Retrieval-Augmented Generation (RAG) powered by LangChain.

## Features

- **Two ways to load a repo:** paste a GitHub URL or upload a ZIP file
- **Smart scanning:** recursively walks the repo, skipping `node_modules`, `.git`, `dist`, `build`, `venv`, `__pycache__`, and binary files
- **Language-aware chunking:** Python, JavaScript, TypeScript, Java, HTML, CSS, JSON, and Markdown are split with syntax-aware splitters
- **FAISS vector store:** embeddings are persisted locally and reloadable
- **Conversational chat:** maintains short-term chat history so follow-up questions work naturally
- **Source citations:** every answer shows which files were used to generate it
- **Swappable LLM provider:** all model calls are isolated in `rag.py`
- **Clear error handling:** invalid URLs, empty repos, unsupported files, and missing API keys all produce friendly messages

## Project Structure

```
github-chatbot/
├── app.py              # Streamlit UI
├── rag.py              # Embeddings, FAISS indexing, and the chat chain
├── repo_loader.py       # Repo cloning, ZIP extraction, file scanning
├── requirements.txt
├── .env.example
├── README.md
├── data/               # Cloned/extracted repos (gitignored)
└── indexes/            # Saved FAISS indexes (gitignored)
```

## Installation

```bash
git clone https://github.com/leonce12/github-chatbot.git
cd github-chatbot
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Environment Setup

Copy the example env file and add your OpenAI API key:

```bash
cp .env.example .env
```

```
OPENAI_API_KEY=your_key_here
```

## Running Locally

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

### Using the app

1. Paste a GitHub repository URL **or** upload a ZIP file in the sidebar.
2. Click **Index Repository** and wait for indexing to finish.
3. Ask questions in the chat box, e.g.:
   - "What does this project do?"
   - "Explain the architecture."
   - "Where is authentication implemented?"
   - "What are possible bugs?"
   - "What security issues do you see?"
4. Expand **Sources** under any answer to see which files were used.

## Screenshots

Screenshots have not been added yet. They will be captured from a local run against a public repository.

## Swapping the LLM Provider

All model instantiation lives in two functions in `rag.py`:

```python
def get_embeddings() -> OpenAIEmbeddings: ...
def get_llm(model: str = "gpt-4o-mini", ...) -> ChatOpenAI: ...
```

Replace these with any other LangChain-compatible chat model or embeddings class (e.g. `ChatAnthropic`, `HuggingFaceEmbeddings`) to switch providers.

## Streamlit Cloud Deployment

1. Fork or push this repository to your GitHub account.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in.
3. Click **New app**, select your repo, branch (`main`), and set the main file to `app.py`.
4. Under **Advanced settings → Secrets**, add:
   ```
   OPENAI_API_KEY = "your_key_here"
   ```
5. Click **Deploy**. Streamlit Cloud will install `requirements.txt` and launch the app automatically.

## Tech Stack

- Python 3.11+
- LangChain (`langchain`, `langchain-community`, `langchain-openai`, `langchain-text-splitters`)
- FAISS (`faiss-cpu`)
- OpenAI Embeddings & Chat Models
- Streamlit
- GitPython
- python-dotenv

## Security considerations

- Source code from the indexed repository is sent to the OpenAI API to create embeddings and answer questions. Do not index private or confidential code unless that is acceptable.
- Saved FAISS indexes are loaded with `allow_dangerous_deserialization=True`, which unpickles files from disk. Only load indexes this app created on your own machine; never load an index file from someone else.
- The API key is read from `.env`, which is excluded from version control.

## Limitations and future improvements

- Answers are only as good as the retrieved chunks; questions about the whole architecture of a large repository can miss relevant files.
- Chat history is short-term and kept in the Streamlit session only.
- Answer quality has not been formally evaluated.
- Possible additions: a local embedding model option, incremental re-indexing when a repository changes, and an index format that avoids pickle.

## License

MIT
