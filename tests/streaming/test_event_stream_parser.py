"""Regression tests for the AWS event-stream streaming parser.

Covers issues #146 (Cohere) and #147 (Llama-3) where the previous
substring-based parser silently yielded nothing for model schemas that don't
match the default `delta.text` JSONPath.
"""

import logging

import pytest


def _collect_sync(route_service, response, path):
    return list(route_service._stream_text_sync(response, path))


async def _collect_async(route_service, response, path):
    return [chunk async for chunk in route_service._stream_text_async(response, path)]


# --- Sync path --------------------------------------------------------------


def test_llama3_eventstream_yields_generation(
    route_service, llama_eventstream_response
):
    out = _collect_sync(route_service, llama_eventstream_response, "generation")
    assert out == ["Hello", " world", "!"]


def test_cohere_eventstream_yields_text(route_service, cohere_eventstream_response):
    out = _collect_sync(route_service, cohere_eventstream_response, "text")
    assert out == ["Hello", " world", "!"]


def test_claude_eventstream_yields_delta_text(
    route_service, claude_eventstream_response
):
    """Regression: existing Claude behavior must keep working."""
    out = _collect_sync(route_service, claude_eventstream_response, "delta.text")
    assert out == ["Hello", " world", "!"]


def test_eventstream_with_wrong_path_yields_nothing_and_warns_once(
    route_service, llama_eventstream_response, caplog
):
    caplog.set_level(logging.WARNING, logger="highflame.services.route_service")
    out = _collect_sync(route_service, llama_eventstream_response, "delta.text")
    assert out == []
    warnings = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and "did not match" in r.getMessage()
    ]
    # Exactly one warning regardless of how many chunks missed.
    assert len(warnings) == 1
    assert "'delta.text'" in warnings[0].getMessage()


# --- Async path -------------------------------------------------------------


@pytest.mark.asyncio
async def test_llama3_eventstream_async(route_service, llama_eventstream_response):
    out = await _collect_async(route_service, llama_eventstream_response, "generation")
    assert out == ["Hello", " world", "!"]


@pytest.mark.asyncio
async def test_cohere_eventstream_async(route_service, cohere_eventstream_response):
    out = await _collect_async(route_service, cohere_eventstream_response, "text")
    assert out == ["Hello", " world", "!"]


@pytest.mark.asyncio
async def test_claude_eventstream_async(route_service, claude_eventstream_response):
    out = await _collect_async(route_service, claude_eventstream_response, "delta.text")
    assert out == ["Hello", " world", "!"]


# --- SSE path ---------------------------------------------------------------


def test_openai_sse_yields_delta_content(route_service, openai_sse_response):
    out = _collect_sync(route_service, openai_sse_response, "choices[0].delta.content")
    assert out == ["Hello", " world", "!"]


@pytest.mark.asyncio
async def test_openai_sse_async(route_service, openai_sse_response):
    out = await _collect_async(
        route_service, openai_sse_response, "choices[0].delta.content"
    )
    assert out == ["Hello", " world", "!"]


# --- Empty-string match semantics (review feedback) ------------------------


def test_empty_content_chunk_does_not_warn(
    route_service, openai_sse_with_empty_response, caplog
):
    """Empty-string chunks (legitimate keep-alives) must not trigger the
    'did not match' warning. Only true path-misses should warn."""
    caplog.set_level(logging.WARNING, logger="highflame.services.route_service")
    out = list(
        route_service._stream_text_sync(
            openai_sse_with_empty_response, "choices[0].delta.content"
        )
    )
    # The empty chunk yields nothing but the non-empty ones do.
    assert out == ["Hello", " world"]
    warnings = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and "did not match" in r.getMessage()
    ]
    assert warnings == []


def test_extract_text_distinguishes_miss_from_empty(route_service):
    from jsonpath_ng import parse

    expr = parse("delta.content")
    # Path missing entirely -> None
    assert route_service._extract_text({"other": "x"}, expr) is None
    # Path matches an empty string -> "" (NOT None)
    assert route_service._extract_text({"delta": {"content": ""}}, expr) == ""
    # Path matches a non-empty string -> the string
    assert route_service._extract_text({"delta": {"content": "hi"}}, expr) == "hi"
    # Path matches a non-string value -> None (treated as miss, debug-logged)
    assert route_service._extract_text({"delta": {"content": 42}}, expr) is None
    # Path matches null -> None
    assert route_service._extract_text({"delta": {"content": None}}, expr) is None


# --- Robustness -------------------------------------------------------------


def test_invalid_jsonpath_yields_nothing_without_raising(
    route_service, llama_eventstream_response
):
    # Garbage JSONPath should be compiled defensively, not crash mid-stream.
    out = _collect_sync(route_service, llama_eventstream_response, "@@@bad@@@")
    assert out == []


@pytest.mark.asyncio
async def test_sync_and_async_agree(
    route_service, llama_eventstream_response, cohere_eventstream_response
):
    """Sync and async paths must produce identical output for the same fixture."""
    for fixture, path in [
        (llama_eventstream_response, "generation"),
        (cohere_eventstream_response, "text"),
    ]:
        sync_out = _collect_sync(route_service, fixture, path)
        async_out = await _collect_async(route_service, fixture, path)
        assert sync_out == async_out
