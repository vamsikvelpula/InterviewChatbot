"""RAG layer: parse résumé, extract metadata, chunk, embed, store in Chroma."""
import os
import re
import tempfile
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")


def _embeddings():
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=EMBED_MODEL)


def _chroma(session_id: str):
    from langchain_chroma import Chroma
    return Chroma(
        collection_name=f"resume_{session_id}",
        embedding_function=_embeddings(),
        persist_directory=CHROMA_DIR,
    )


def _load_file(path: str, suffix: str):
    suffix = suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(path).load()
    if suffix in (".docx", ".doc"):
        return Docx2txtLoader(path).load()
    return TextLoader(path, encoding="utf-8", autodetect_encoding=True).load()


NAME_BLOCKLIST = {
    # document-type words
    "curriculum", "vitae", "resume", "résumé", "cv",
    # common section headers that look name-like
    "objective", "summary", "profile", "contact", "about",
    "skill", "skills", "skillset", "skill set", "technical skills",
    "experience", "work experience", "professional experience",
    "education", "academic", "qualifications",
    "projects", "project", "publications", "certifications", "certification",
    "achievements", "awards", "interests", "hobbies", "references",
    "career", "objective", "personal details", "personal information",
    "languages", "tools", "technologies",
}
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
URL_RE = re.compile(r"https?://|www\.|linkedin\.com|github\.com", re.I)


def _titlecase(s: str) -> str:
    parts = []
    for tok in s.split():
        if len(tok) <= 3 and tok.isupper():
            parts.append(tok.capitalize())
        elif tok.isupper():
            parts.append(tok.title())
        else:
            parts.append(tok)
    return " ".join(parts)


def _looks_like_name(line: str) -> bool:
    """Decide whether a line is plausibly the candidate's name."""
    if not line or len(line) > 60:
        return False
    if EMAIL_RE.search(line) or PHONE_RE.search(line) or URL_RE.search(line):
        return False
    low = line.lower().strip(" :|-•·")
    if low in NAME_BLOCKLIST:
        return False
    if any(low == w or low.startswith(w + " ") or low.endswith(" " + w) for w in NAME_BLOCKLIST):
        return False
    # Reject lines that contain digits, ampersands, slashes, or punctuation typical of headers
    if re.search(r"[\d/&|]", line):
        return False
    tokens = re.findall(r"[A-Za-zÀ-ÿ.'-]+", line)
    if not (1 < len(tokens) <= 5):
        return False
    # Each token should be alphabetic and not be a blocklisted word
    for t in tokens:
        if t.lower() in NAME_BLOCKLIST:
            return False
        if len(t) == 1 and t != t.upper():
            return False
    # Accept either Title Case or ALL CAPS lines (resumes often use ALL CAPS for the name)
    title_case = all(t[0].isupper() for t in tokens if t[0].isalpha())
    return title_case


def _extract_name(text: str) -> str | None:
    """Heuristic: the candidate's name is usually one of the first few non-empty,
    name-shaped lines, and is NOT a section header like 'SKILL SET'."""
    if not text:
        return None
    for raw in text.splitlines()[:25]:
        line = raw.strip(" \t:•·|-")
        if _looks_like_name(line):
            return _titlecase(line)
    return None


FILENAME_NOISE = {
    "resume", "résumé", "cv", "curriculum", "vitae",
    "final", "draft", "updated", "latest", "new", "old",
    "copy", "v1", "v2", "v3", "v4", "v5",
    "doc", "docx", "pdf", "txt",
}


def _name_from_filename(filename: str) -> str | None:
    """Pull the candidate's name from the filename, e.g. 'sandeep_resume.docx' -> 'Sandeep'."""
    if not filename:
        return None
    stem = Path(filename).stem  # drop extension
    # Split on common separators and drop noise tokens like 'resume', 'cv', 'final', version numbers
    tokens = re.split(r"[\s_\-.]+", stem)
    cleaned = []
    for tok in tokens:
        if not tok:
            continue
        if tok.lower() in FILENAME_NOISE:
            continue
        if re.fullmatch(r"\d+", tok):  # pure number — version or date
            continue
        if not re.search(r"[A-Za-zÀ-ÿ]", tok):
            continue
        cleaned.append(tok)
    if not cleaned or len(cleaned) > 4:
        return None
    return " ".join(_titlecase(t) for t in cleaned)


def parse_resume(file_bytes: bytes, filename: str) -> dict:
    """Parse résumé text + extract name/email — no LLM, no API key required.

    Name extraction order:
      1. Filename (e.g. 'sandeep_resume.docx' -> 'Sandeep')
      2. First name-shaped line near the top of the document.
    """
    suffix = Path(filename).suffix or ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        docs = _load_file(tmp_path, suffix)
        full_text = "\n".join(d.page_content for d in docs)

        name = _name_from_filename(filename) or _extract_name(full_text)
        email_match = EMAIL_RE.search(full_text)
        return {
            "docs": docs,
            "full_text": full_text,
            "name": name,
            "email": email_match.group(0) if email_match else None,
        }
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def index_for_rag(session_id: str, docs, filename: str) -> int:
    """Embed + persist parsed résumé chunks to Chroma. Requires OPENAI_API_KEY."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    for c in chunks:
        c.metadata["session_id"] = session_id
        c.metadata["filename"] = filename
    store = _chroma(session_id)
    store.add_documents(chunks)
    return len(chunks)


def retrieve_context(session_id: str, query: str, k: int = 4) -> str:
    """Retrieve top-k résumé chunks relevant to the query."""
    try:
        store = _chroma(session_id)
        results = store.similarity_search(query, k=k)
    except Exception:
        return ""
    if not results:
        return ""
    return "\n\n---\n\n".join(r.page_content for r in results)
