import re
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader, TextLoader, WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

_ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5}(?:v\d+)?)")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True
)
_md_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.MARKDOWN, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True
)

def _stamp_title(docs: list[Document], title: str) -> list[Document]:
    """
    Attach a shared `title` to every chunk's metadata so retrieved chunks
    can be grouped and displayed by source in the sidebar and answer views.

    All loaders funnel through this helper because chunks lose their origin
    once the splitter runs — we need to re-stamp them with a canonical title
    before they enter the vector store.
    """
    for doc in docs:
        doc.metadata["title"] = title
    return docs

def load_pdf(file_path: str) -> list[Document]:
    """
    Load a PDF via PyMuPDF and split it into overlapping chunks.

    The filename stem is used as the title so users see a recognizable name
    in the loaded-documents list instead of a temp path. PyMuPDF is used
    (rather than PyPDF) because it handles multi-column research paper
    layouts and embedded fonts more reliably.
    """
    docs = PyMuPDFLoader(file_path).load()
    return _stamp_title(_splitter.split_documents(docs), Path(file_path).stem)


def load_text(file_path: str) -> list[Document]:
    """
    Load a plain-text file (UTF-8) and split it with the generic recursive
    splitter.

    Used for `.txt` uploads. The generic splitter is fine here because
    plain text has no structural markers worth preserving — chunk boundaries
    are chosen purely by size and paragraph/sentence separators.
    """
    docs = TextLoader(file_path, encoding="utf-8").load()
    return _stamp_title(_splitter.split_documents(docs), Path(file_path).stem)


def load_markdown(file_path: str) -> list[Document]:
    """
    Load a Markdown file and split it with the Markdown-aware splitter.

    The Markdown splitter respects heading levels and code fences, which
    preserves semantic structure much better than the generic splitter —
    important for retrieval quality when users upload structured notes or
    README-style documents.
    """
    docs = TextLoader(file_path, encoding="utf-8").load()
    return _stamp_title(_md_splitter.split_documents(docs), Path(file_path).stem)

def load_webpage(url: str) -> list[Document]:
    """
    Fetch a web page via WebBaseLoader and split its extracted text.

    A 30-second request timeout is enforced so a slow site can't hang the
    Streamlit worker. The page's own `<title>` (if any) is preferred over
    the raw URL for display, since it's more meaningful in the sidebar.
    """
    docs = WebBaseLoader(url, requests_kwargs={"timeout": 30}).load()
    title = (docs[0].metadata.get("title") or url) if docs else url
    return _stamp_title(_splitter.split_documents(docs), title)

def _extract_arxiv_id(query: str) -> str | None:
    """Return bare ArXiv ID (no version suffix) if one appears in the query."""
    m = _ARXIV_ID_RE.search(query)
    if m:
        return re.sub(r"v\d+$", "", m.group(1))
    return None


def _arxiv_api_lookup(arxiv_id: str) -> str:
    """Fetch paper title by ID from the ArXiv Atom API."""
    url = f"https://export.arxiv.org/api/query?id_list={arxiv_id}"
    with urllib.request.urlopen(url, timeout=10) as resp:
        xml = resp.read().decode()
    titles = re.findall(r"<title>(.*?)</title>", xml, re.DOTALL)
    return titles[1].strip() if len(titles) > 1 else arxiv_id

    
def _arxiv_search(query: str) -> str:
    """Search ArXiv Atom API by title phrase and return the top result's bare paper ID."""
    phrase = query.strip('"')
    search_query = urllib.parse.quote(f'ti:"{phrase}"')
    url = f"https://export.arxiv.org/api/query?search_query={search_query}&max_results=1&sortBy=relevance"
    with urllib.request.urlopen(url, timeout=15) as resp:
        xml = resp.read().decode()
    m = re.search(r"<id>https?://arxiv\.org/abs/(\d{4}\.\d{4,5}(?:v\d+)?)</id>", xml)
    if not m:
        raise ValueError(f"No ArXiv paper found for: {query}")
    return re.sub(r"v\d+$", "", m.group(1))


def _load_arxiv_by_id(arxiv_id: str) -> list[Document]:
    """Download and chunk an ArXiv paper PDF by its bare ID."""
    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
    with urllib.request.urlopen(pdf_url, timeout=60) as resp:
        pdf_bytes = resp.read()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name
        docs = PyMuPDFLoader(tmp_path).load()
        if not docs:
            raise ValueError(f"Could not load PDF for ArXiv ID: {arxiv_id}")
        title = (docs[0].metadata.get("title") or "").strip() or _arxiv_api_lookup(arxiv_id)
        return _stamp_title(_splitter.split_documents(docs), title)
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


def load_arxiv(query: str) -> list[Document]:
    """
    Public entry point for loading an ArXiv paper by either bare ID or title.

    The query is first scanned for an ArXiv-ID pattern; if none is found we
    fall back to a title search against the ArXiv Atom API. This dual mode
    lets the user paste `1706.03762` OR type `Attention Is All You Need`
    without needing a separate input field for each case.
    """
    arxiv_id = _extract_arxiv_id(query) or _arxiv_search(query)
    return _load_arxiv_by_id(arxiv_id)


def load_document(source: str) -> list[Document]:
    """Dispatch to the appropriate loader based on URL prefix or file extension."""
    if source.startswith(("http://", "https://")):
        return load_webpage(source)
    ext = Path(source).suffix.lower()
    if ext == ".pdf":
        return load_pdf(source)
    if ext == ".txt":
        return load_text(source)
    if ext in (".md", ".markdown"):
        return load_markdown(source)
    raise ValueError(f"Unsupported file type: {ext}")
