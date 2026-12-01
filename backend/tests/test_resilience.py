"""Chroma outages and failing APIs: the app degrades to BM25 instead of crashing or hanging."""

from types import SimpleNamespace

import httpx
import openai
import pytest

from src.rag import pipeline, retrieval
from src.rag.retrieval import ChromaUnavailableError, LazyChromaCollection
from src.rag.retry import is_transient, retry_transient
from utils.models import HandbookDoc, Result

REQUEST = httpx.Request("POST", "https://api.example.com")


def _status_error(status: int) -> openai.APIStatusError:
    cls = {401: openai.AuthenticationError, 429: openai.RateLimitError}.get(
        status, openai.InternalServerError if status >= 500 else openai.BadRequestError
    )
    return cls("error", response=httpx.Response(status, request=REQUEST), body=None)


@pytest.mark.parametrize(
    "exc, expected",
    [
        (httpx.ConnectError("down"), True),
        (openai.APITimeoutError(request=REQUEST), True),
        (_status_error(429), True),
        (_status_error(503), True),
        (_status_error(401), False),
        (_status_error(400), False),
        (Exception("Permission denied."), False),
    ],
)
def test_is_transient(exc, expected):
    assert is_transient(exc) is expected


def test_retry_gives_up_at_once_on_permanent_errors():
    calls = []

    @retry_transient
    def rejected():
        calls.append(1)
        raise _status_error(401)

    with pytest.raises(openai.AuthenticationError):
        rejected()
    assert len(calls) == 1


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _lazy(monkeypatch, connect):
    monkeypatch.setattr(retrieval, "get_chroma_collection", connect)
    clock = FakeClock()
    return LazyChromaCollection("docs", "key", "tenant", "db", retry_after=60, clock=clock), clock


def test_lazy_collection_waits_before_reconnecting(monkeypatch):
    attempts = []

    def connect(*_):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("Permission denied.")
        return SimpleNamespace(query=lambda **_: "results")

    lazy, clock = _lazy(monkeypatch, connect)
    with pytest.raises(RuntimeError):
        lazy.connect()
    with pytest.raises(ChromaUnavailableError):
        lazy.query()  # inside the cooldown: no new attempt
    assert len(attempts) == 1 and not lazy.connected

    clock.now = 61
    assert lazy.query() == "results"
    assert len(attempts) == 2 and lazy.connected


def test_lazy_collection_drops_connection_when_a_query_fails(monkeypatch):
    def query(**_):
        raise RuntimeError("Permission denied.")

    lazy, _ = _lazy(monkeypatch, lambda *_: SimpleNamespace(query=query))
    lazy.connect()
    with pytest.raises(RuntimeError):
        lazy.query()
    assert not lazy.connected


class FakeBM25:
    def search(self, query, top_k=5):
        return [Result(page_content=f"keyword hit for {query}", metadata={"doc_id": "doc-1"})]


def _failing_semantic(*_, **__):
    raise ChromaUnavailableError("down")


def test_fetch_context_falls_back_to_bm25(monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "fetch_context_unranked", _failing_semantic)
    chunks = pipeline.fetch_context(
        "holidays",
        [],
        collection=None,
        openai_client=None,
        config={"use_query_rewriting": False, "use_reranking": False, "bm25_index": FakeBM25()},
    )
    assert [c.page_content for c in chunks] == ["keyword hit for holidays"]
    assert "Semantic search unavailable" in capsys.readouterr().out


def test_fetch_context_raises_without_bm25(monkeypatch):
    monkeypatch.setattr(pipeline, "fetch_context_unranked", _failing_semantic)
    with pytest.raises(ChromaUnavailableError):
        pipeline.fetch_context(
            "holidays",
            [],
            collection=None,
            openai_client=None,
            config={"use_query_rewriting": False, "use_reranking": False},
        )


def test_rag_service_starts_when_chroma_rejects_the_key(monkeypatch, capsys):
    from src import rag_service as rag_service_module

    def rejected(*_):
        raise RuntimeError("Permission denied.")

    monkeypatch.setattr(retrieval, "get_chroma_collection", rejected)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("CHROMA_API_KEY", "test")
    monkeypatch.setenv("TENANT_CHROMA", "test")
    service = rag_service_module.RAGService(
        config={
            "vector_db": {"collection_name": "docs", "database": "db"},
            "use_keyword_search": True,
        },
        handbook_docs=[
            HandbookDoc(
                id="d", title="Holidays", category="Benefits", content="25 days annual leave"
            )
        ],
    )
    assert service.semantic_search_available is False
    assert service.bm25_index is not None
    assert "Semantic search unavailable" in capsys.readouterr().out


def test_chroma_requests_time_out_when_chroma_hangs(monkeypatch):
    """A Chroma that accepts the connection but never answers must fail fast (then BM25 takes
    over), not hold the chat. Also fails if a chromadb upgrade stops honouring the timeout."""
    import socket
    import threading
    import time

    import chromadb

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    accepted = []
    threading.Thread(target=lambda: accepted.append(server.accept()), daemon=True).start()
    monkeypatch.setattr(retrieval, "CHROMA_TIMEOUT_SECONDS", 0.5)

    started = time.monotonic()
    try:
        with pytest.raises(ValueError, match="timed out"):  # chromadb wraps httpx.ReadTimeout
            chromadb.CloudClient(
                api_key="test",
                tenant="test",
                database="test",
                cloud_host="127.0.0.1",
                cloud_port=server.getsockname()[1],
                enable_ssl=False,
            )
    finally:
        server.close()
    assert time.monotonic() - started < 5
