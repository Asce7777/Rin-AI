from __future__ import annotations

import argparse
import json
from pathlib import Path


def split_bytes(data: bytes, chunk_size: int) -> list[bytes]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    return [data[i : i + chunk_size] for i in range(0, len(data), chunk_size)]


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate byte-safe chunked write actions.")
    ap.add_argument("input", help="Input file path")
    ap.add_argument("--path", required=True, help="Target path for tool writes")
    ap.add_argument("--chunk-bytes", type=int, default=8000, help="Chunk size in bytes")
    ap.add_argument("--jsonl", help="Optional JSONL output path (tool calls)")
    ap.add_argument("--schema-version", default="1", help="Schema version for JSONL records")
    args = ap.parse_args()

    data = Path(args.input).read_bytes()
    chunks = split_bytes(data, args.chunk_bytes)
    offset = 0
    out_f = None
    if args.jsonl:
        out_path = Path(args.jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_f = out_path.open("w", encoding="utf-8")

    for idx, chunk in enumerate(chunks, start=1):
        try:
            text = chunk.decode("utf-8", errors="strict")
        except UnicodeDecodeError as e:
            raise ValueError(
                "Input contains non-UTF8 bytes. This helper currently supports text files only. "
                "Convert to UTF-8 or add a base64 chunk tool."
            ) from e
        action = {
            "schema_version": args.schema_version,
            "tool": "write_file_chunk",
            "confirm": True,
            "args": {"path": args.path, "content": text, "offset": offset, "chunk_index": idx},
        }
        args_json = json.dumps(action["args"], ensure_ascii=False)
        line = f"ACTION:TOOL name=write_file_chunk confirm=true args={args_json}"
        if out_f:
            out_f.write(json.dumps(action, ensure_ascii=False) + "\n")
        else:
            print(line)
        offset += len(chunk)

    if out_f:
        out_f.close()


if __name__ == "__main__":
    main()
