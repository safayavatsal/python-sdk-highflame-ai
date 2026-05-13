"""Build synthetic AWS event-stream fixtures for streaming parser tests.

Re-run this script if AWS changes the event-stream framing format. It produces
deterministic .bin fixtures next to this file.

The frame format (per AWS docs):
  [total_length:4 BE][headers_length:4 BE][prelude_crc:4 BE]
  [headers][payload]
  [message_crc:4 BE]

A header is encoded as:
  [name_len:1][name:bytes][value_type:1][value_len:2 BE][value:bytes]

We use only one header: `:message-type` = `event` (string, type 7).
"""

import base64
import binascii
import json
import struct
from pathlib import Path
from typing import List


HEADER_TYPE_STRING = 7


def _encode_string_header(name: str, value: str) -> bytes:
    name_bytes = name.encode("utf-8")
    value_bytes = value.encode("utf-8")
    return (
        struct.pack(">B", len(name_bytes))
        + name_bytes
        + struct.pack(">B", HEADER_TYPE_STRING)
        + struct.pack(">H", len(value_bytes))
        + value_bytes
    )


def encode_frame(payload: bytes) -> bytes:
    headers = _encode_string_header(":message-type", "event")
    headers_len = len(headers)
    total_len = 4 + 4 + 4 + headers_len + len(payload) + 4
    prelude = struct.pack(">II", total_len, headers_len)
    prelude_crc = binascii.crc32(prelude) & 0xFFFFFFFF
    pre_message = prelude + struct.pack(">I", prelude_crc) + headers + payload
    message_crc = binascii.crc32(pre_message) & 0xFFFFFFFF
    return pre_message + struct.pack(">I", message_crc)


def encode_bedrock_chunks(model_chunks: List[dict]) -> bytes:
    """Wrap each model chunk dict as Bedrock's `{"bytes": "<b64>"}` envelope.

    Bedrock event-stream payloads are JSON of shape {"bytes": "<base64-json>"}
    where the base64-decoded bytes are the model's native chunk.
    """
    out = b""
    for chunk in model_chunks:
        inner = json.dumps(chunk).encode("utf-8")
        envelope = json.dumps({"bytes": base64.b64encode(inner).decode("ascii")})
        out += encode_frame(envelope.encode("utf-8"))
    return out


def encode_raw_chunks(model_chunks: List[dict]) -> bytes:
    """For providers that emit raw JSON payloads (no base64 envelope)."""
    out = b""
    for chunk in model_chunks:
        out += encode_frame(json.dumps(chunk).encode("utf-8"))
    return out


def encode_sse_chunks(chunks: List[dict]) -> bytes:
    """Standard SSE: `data: <json>\\n\\n` per chunk, terminating with [DONE]."""
    lines = []
    for chunk in chunks:
        lines.append(f"data: {json.dumps(chunk)}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def main():
    out_dir = Path(__file__).parent

    # Llama-3 on Bedrock: top-level `generation` field.
    llama_chunks = [
        {"generation": "Hello", "generation_token_count": 1, "stop_reason": None},
        {"generation": " world", "generation_token_count": 2, "stop_reason": None},
        {"generation": "!", "generation_token_count": 3, "stop_reason": "stop"},
    ]
    (out_dir / "bedrock_llama3_chunks.bin").write_bytes(
        encode_bedrock_chunks(llama_chunks)
    )

    # Cohere Command on Bedrock: top-level `text` field.
    cohere_chunks = [
        {"text": "Hello", "is_finished": False, "index": 0},
        {"text": " world", "is_finished": False, "index": 1},
        {"text": "!", "is_finished": True, "index": 2},
    ]
    (out_dir / "bedrock_cohere_chunks.bin").write_bytes(
        encode_bedrock_chunks(cohere_chunks)
    )

    # Claude on Bedrock: nested `delta.text` (regression — must keep working).
    claude_chunks = [
        {"type": "content_block_delta", "delta": {"text": "Hello"}},
        {"type": "content_block_delta", "delta": {"text": " world"}},
        {"type": "content_block_delta", "delta": {"text": "!"}},
    ]
    (out_dir / "bedrock_claude_chunks.bin").write_bytes(
        encode_bedrock_chunks(claude_chunks)
    )

    # OpenAI-style SSE: `choices[0].delta.content`.
    openai_chunks = [
        {"choices": [{"delta": {"content": "Hello"}}]},
        {"choices": [{"delta": {"content": " world"}}]},
        {"choices": [{"delta": {"content": "!"}}]},
    ]
    (out_dir / "openai_sse_chunks.txt").write_bytes(encode_sse_chunks(openai_chunks))

    # OpenAI-style SSE with an empty-content keep-alive chunk in the middle.
    # The first chunk in a real OpenAI stream often has delta = {"role": "assistant"}
    # with no `content` key (path miss), and intermediate empty `content: ""` chunks
    # can also appear. Both should NOT trigger the "did-not-match" warning.
    openai_with_empty = [
        {"choices": [{"delta": {"content": "Hello"}}]},
        {"choices": [{"delta": {"content": ""}}]},  # legitimate empty chunk
        {"choices": [{"delta": {"content": " world"}}]},
    ]
    (out_dir / "openai_sse_with_empty.txt").write_bytes(
        encode_sse_chunks(openai_with_empty)
    )

    print(f"Wrote fixtures to {out_dir}")


if __name__ == "__main__":
    main()
