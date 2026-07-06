import os

from dotenv import load_dotenv
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_core.documents import Document
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

load_dotenv()

# ----- config ---------------------
EMBEDDING_DIM = 1536 # text-embedding-3-small

#--------- Singletons ----------------------------

base_embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
embedding_file_store = LocalFileStore("./embedding_cache/")
embeddings = CacheBackedEmbeddings.from_bytes_store(
    base_embeddings,
    embedding_file_store,
    namespace=base_embeddings.model,
    query_embedding_cache=True,
    key_encoder="blake2b",
)

qdrant_client = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ["QDRANT_API_KEY"],
    timeout=120,
)


# ── Collection ───────────────────────────────────────────────────────────────

def get_collection_name(session_id: str) -> str:
    """
    Derive a Qdrant collection name from a session ID.

    Hyphens in UUIDs are replaced with underscores because Qdrant collection
    names must be valid identifiers. Prefixing with `papeer_` namespaces
    them so multiple apps can share the same Qdrant instance without
    colliding.
    """
    return f"papeer_{session_id.replace('-', '_')}"


def get_vectorstore(session_id: str) -> QdrantVectorStore:
    """
    Return the Qdrant vector store for a session, creating the collection
    on demand.

    Each session gets its own collection so uploaded papers are isolated —
    the RAG agent for session A never retrieves from session B's documents.
    The collection is created lazily on first access rather than at session
    creation to avoid an empty collection for sessions the user never
    uploads to.
    """
    collection_name = get_collection_name(session_id)
    if not qdrant_client.collection_exists(collection_name):
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
    return QdrantVectorStore(
        client=qdrant_client,
        collection_name=collection_name,
        embedding=embeddings,
    )


# ── Public API ───────────────────────────────────────────────────────────────

def add_paper(docs: list[Document], session_id: str) -> None:
    """
    Index already-chunked document pieces into the session's collection.

    The caller is responsible for chunking and title-stamping (handled in
    `paper_loader`) — this function is purely the write-side of the vector
    store so ingestion pipelines stay small and single-purpose.
    """
    get_vectorstore(session_id).add_documents(docs)


def list_papers(session_id: str) -> list[str]:
    """
    Return the distinct paper titles currently indexed under a session.

    Used by the sidebar to render the "Loaded Documents" list. We scroll
    through the collection in pages of 100 (Qdrant's default paging) and
    deduplicate on the metadata `title` set by `_stamp_title`, because each
    paper contributes many chunks — otherwise the sidebar would show one
    entry per chunk.
    """
    collection_name = get_collection_name(session_id)
    if not qdrant_client.collection_exists(collection_name):
        return []
    seen: set[str] = set()
    titles: list[str] = []
    offset = None
    while True:
        points, offset = qdrant_client.scroll(
            collection_name=collection_name,
            with_payload=True,
            limit=100,
            offset=offset,
        )
        for point in points:
            title = (point.payload or {}).get("metadata", {}).get("title")
            if title and title not in seen:
                seen.add(title)
                titles.append(title)
        if offset is None:
            break
    return titles


def search(query: str, session_id: str, k: int = 4) -> list[Document]:
    """
    Similarity-search the session's collection and return the top-k chunks.

    Wraps Qdrant's `similarity_search` so the rest of the app (in particular
    the retrieval tool inside the RAG graph) doesn't have to know about
    collection naming or client wiring — it just asks for chunks matching a
    query for a given session.
    """
    return get_vectorstore(session_id).similarity_search(query, k=k)

