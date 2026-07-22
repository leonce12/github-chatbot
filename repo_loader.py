"""Repository loading utilities: clone GitHub repos, extract ZIPs, and scan source files."""
import os
import shutil
import zipfile
from pathlib import Path
from typing import List

from git import Repo, GitCommandError
from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".html", ".css", ".json", ".md",
}

IGNORE_DIRS = {"node_modules", ".git", "dist", "build", "venv", "__pycache__", ".venv", "env"}

MAX_FILE_SIZE_BYTES = 500_000  # skip unusually large files (likely generated/binary-ish)


class RepoLoadError(Exception):
    """Raised when a repository cannot be loaded, cloned, extracted, or is empty."""


def clone_repo(url: str, dest_dir: str) -> str:
    """Clone a GitHub repository into dest_dir. Returns the local path."""
    if not url.startswith(("http://", "https://", "git@")):
        raise RepoLoadError("Invalid repository URL. Use a full GitHub URL, e.g. https://github.com/user/repo")
    if os.path.exists(dest_dir):
        shutil.rmtree(dest_dir)
    try:
        Repo.clone_from(url, dest_dir, depth=1)
    except GitCommandError as e:
        raise RepoLoadError(f"Could not clone repository. Check the URL and access rights. Details: {e}")
    return dest_dir


def extract_zip(zip_path: str, dest_dir: str) -> str:
    """Extract an uploaded ZIP file into dest_dir. Returns the local path."""
    if os.path.exists(dest_dir):
        shutil.rmtree(dest_dir)
    os.makedirs(dest_dir, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest_dir)
    except zipfile.BadZipFile:
        raise RepoLoadError("Uploaded file is not a valid ZIP archive.")
    return dest_dir


def _is_binary(file_path: Path) -> bool:
    """Heuristic check for binary files by sniffing for null bytes."""
    try:
        with open(file_path, "rb") as f:
            chunk = f.read(1024)
        return b"\x00" in chunk
    except OSError:
        return True


def load_repo_files(root_dir: str) -> List[Document]:
    """Recursively scan root_dir and return LangChain Documents for all supported,
    non-ignored, non-binary source files. Raises RepoLoadError if none are found."""
    documents: List[Document] = []
    root_path = Path(root_dir)

    if not root_path.exists():
        raise RepoLoadError(f"Path does not exist: {root_dir}")

    for path in root_path.rglob("*"):
        if path.is_dir():
            continue
        if any(part in IGNORE_DIRS for part in path.parts):
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > MAX_FILE_SIZE_BYTES or size == 0:
            continue
        if _is_binary(path):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if not text.strip():
            continue

        rel_path = str(path.relative_to(root_path))
        documents.append(
            Document(
                page_content=text,
                metadata={"source": rel_path, "extension": path.suffix.lower()},
            )
        )

    if not documents:
        raise RepoLoadError(
            "No supported source files found in this repository. "
            "Supported types: " + ", ".join(sorted(SUPPORTED_EXTENSIONS))
        )

    return documents
