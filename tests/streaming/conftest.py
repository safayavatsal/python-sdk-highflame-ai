from pathlib import Path
from typing import AsyncIterator, Iterator, List
from unittest.mock import MagicMock

import pytest


FIXTURES = Path(__file__).parent / "fixtures"


def _chunked(data: bytes, size: int = 64) -> List[bytes]:
    return [data[i : i + size] for i in range(0, len(data), size)]


class FakeResponse:
    """Minimal stand-in for httpx.Response in streaming tests.

    Supports both sync (iter_bytes/iter_lines) and async (aiter_bytes/aiter_lines)
    interfaces. We drive it from a captured fixture file so the parser sees
    real event-stream / SSE bytes split across multiple chunks (mimicking how
    httpx actually delivers data over the wire).
    """

    def __init__(
        self,
        content: bytes,
        content_type: str,
        status_code: int = 200,
        chunk_size: int = 64,
    ):
        self.headers = {"content-type": content_type}
        self.status_code = status_code
        self._chunks = _chunked(content, chunk_size)
        self._text = content.decode("utf-8", errors="replace")

    def iter_bytes(self) -> Iterator[bytes]:
        for c in self._chunks:
            yield c

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        for c in self._chunks:
            yield c

    def iter_lines(self) -> Iterator[str]:
        for line in self._text.splitlines():
            yield line

    async def aiter_lines(self) -> AsyncIterator[str]:
        for line in self._text.splitlines():
            yield line


@pytest.fixture
def llama_eventstream_response():
    return FakeResponse(
        (FIXTURES / "bedrock_llama3_chunks.bin").read_bytes(),
        content_type="application/vnd.amazon.eventstream",
    )


@pytest.fixture
def cohere_eventstream_response():
    return FakeResponse(
        (FIXTURES / "bedrock_cohere_chunks.bin").read_bytes(),
        content_type="application/vnd.amazon.eventstream",
    )


@pytest.fixture
def claude_eventstream_response():
    return FakeResponse(
        (FIXTURES / "bedrock_claude_chunks.bin").read_bytes(),
        content_type="application/vnd.amazon.eventstream",
    )


@pytest.fixture
def openai_sse_response():
    return FakeResponse(
        (FIXTURES / "openai_sse_chunks.txt").read_bytes(),
        content_type="text/event-stream",
    )


@pytest.fixture
def openai_sse_with_empty_response():
    return FakeResponse(
        (FIXTURES / "openai_sse_with_empty.txt").read_bytes(),
        content_type="text/event-stream",
    )


@pytest.fixture
def route_service():
    from highflame.services.route_service import RouteService

    return RouteService(client=MagicMock())
