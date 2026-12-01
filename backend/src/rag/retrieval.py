"""
ChromaDB retrieval — embed query and fetch similar chunks.

Uses OpenAI embeddings (not ChromaDB's built-in) to match the ingestion pipeline.
"""

import threading
import time

import chromadb
import httpx
from chromadb.api.fastapi import FastAPI as _ChromaHTTP
from openai import OpenAI

from utils.models import Result

from .retry import retry_transient

# Chroma's HTTP client has no timeout (httpx.Client(timeout=None)), so a hung Chroma would hold
# a chat until the Lambda's 120s limit instead of failing over to BM25. CloudClient always
# builds this class, so its constructor is wrapped to bound every request, including the
# identity check CloudClient makes while connecting. Normal calls take well under a second.
CHROMA_TIMEOUT_SECONDS = 10.0
_chroma_http_init = _ChromaHTTP.__init__


def _chroma_http_init_with_timeout(self, system):
    _chroma_http_init(self, system)
    self._session.timeout = httpx.Timeout(CHROMA_TIMEOUT_SECONDS)


_ChromaHTTP.__init__ = _chroma_http_init_with_timeout


def get_chroma_collection(collection_name: str, api_key: str, tenant: str, database: str):
    """
    Connect to ChromaDB Cloud and return the named collection.

    collection_name: Name of the Chroma collection within the database.
    api_key: Chroma Cloud API key.
    tenant: Chroma Cloud tenant identifier.
    database: Chroma Cloud database name (e.g. madetech_handbook).
    """
    chroma = chromadb.CloudClient(
        api_key=api_key,
        tenant=tenant,
        database=database,
    )
    return chroma.get_collection(collection_name)


class ChromaUnavailableError(Exception):
    """Chroma failed recently and the next connection attempt isn't due yet."""


class LazyChromaCollection:
    """
    A Chroma collection that connects on first use instead of at startup.

    If Chroma can't be reached or rejects the key, the app still starts (search falls back to
    BM25) and the connection is tried again after `retry_after` seconds. A query that fails
    drops the connection, so a key revoked while the Lambda is warm is noticed too.
    """

    def __init__(
        self,
        collection_name: str,
        api_key: str,
        tenant: str,
        database: str,
        retry_after: float = 60.0,
        clock=time.monotonic,
    ):
        self._connect_args = (collection_name, api_key, tenant, database)
        self.retry_after = retry_after
        self._clock = clock
        self._collection = None
        self._failed_at: float | None = None
        self._lock = threading.Lock()

    @property
    def connected(self) -> bool:
        return self._collection is not None

    def connect(self):
        """Return the collection, connecting if needed; raises if Chroma is unavailable."""
        collection = self._collection
        if collection is not None:
            return collection
        with self._lock:
            if self._collection is not None:
                return self._collection
            if self._failed_at is not None and self._clock() - self._failed_at < self.retry_after:
                raise ChromaUnavailableError("Chroma failed recently; not retrying yet")
            try:
                self._collection = get_chroma_collection(*self._connect_args)
            except Exception:
                self._failed_at = self._clock()
                raise
            self._failed_at = None
            print(f"✓ Connected to Chroma Cloud collection '{self._connect_args[0]}'")
            return self._collection

    def query(self, **kwargs):
        collection = self.connect()
        try:
            return collection.query(**kwargs)
        except Exception:
            with self._lock:
                if self._collection is collection:
                    self._collection = None
                    self._failed_at = self._clock()
            raise


@retry_transient
def fetch_context_unranked(
    question: str,
    collection,
    openai_client: OpenAI,
    embedding_model: str,
    n_results: int,
) -> list[Result]:
    """
    Semantic search: embed question, query ChromaDB, return top-n chunks.

    Uses OpenAI embeddings (must match ingestion model). ChromaDB returns
    documents and metadatas, which we wrap as Result objects.
    Retries transient API failures (see retry.py).
    """
    response = openai_client.embeddings.create(
        model=embedding_model,
        input=[question],
    )
    query_embedding = response.data[0].embedding

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas"],
    )

    chunks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0], strict=False):
        chunks.append(Result(page_content=doc, metadata=meta))
    return chunks
