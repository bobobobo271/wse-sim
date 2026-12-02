"""Download bounded safetensors headers, never tensor payloads."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess


def fetch(model_dir, output, revision):
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    output.mkdir(parents=True, exist_ok=True)

    def one(shard):
        url = f"https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/{revision}/{shard}"

        def get(start, end, suffix):
            path = output / (shard + suffix)
            headers = output / (shard + suffix + ".http")
            subprocess.run(
                [
                    "curl",
                    "-sSL",
                    "--fail",
                    "--retry",
                    "2",
                    "--max-time",
                    "60",
                    "--range",
                    f"{start}-{end}",
                    "--max-filesize",
                    str(max(1048576, end - start + 1)),
                    "-D",
                    str(headers),
                    url + f"?wse_header={start}-{end}",
                    "-o",
                    str(path),
                ],
                check=True,
            )
            if path.stat().st_size != end - start + 1:
                raise ValueError(f"unexpected HTTP range size: {shard}")
            if (
                f"content-range: bytes {start}-{end}/"
                not in headers.read_text().lower()
            ):
                raise ValueError(f"server did not prove byte range: {shard}")
            return path

        size = int.from_bytes(get(0, 7, ".size").read_bytes(), "little")
        if not 2 <= size <= 4 * 1024 * 1024:
            raise ValueError(f"unreasonable safetensors header size {size}")
        path = get(8, 7 + size, ".header.json")
        tensors = json.loads(path.read_bytes())
        tensors.pop("__metadata__", None)
        return shard, tensors, hashlib.sha256(path.read_bytes()).hexdigest()

    tensors = {}
    hashes = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for shard, entries, digest in pool.map(
            one, sorted(set(index["weight_map"].values()))
        ):
            hashes[shard] = digest
            for name, entry in entries.items():
                if name in tensors or index["weight_map"].get(name) != shard:
                    raise ValueError(f"index/header mismatch {name}")
                tensors[name] = dict(entry, shard=shard)
            print(shard, len(entries), flush=True)
    if set(tensors) != set(index["weight_map"]):
        raise ValueError("header tensor set differs from index")
    total = sum(t["data_offsets"][1] - t["data_offsets"][0] for t in tensors.values())
    if total != index["metadata"]["total_size"]:
        raise ValueError("header byte count differs from weight index")
    result = {
        "revision": revision,
        "total_bytes": total,
        "header_sha256": hashes,
        "tensors": tensors,
    }
    (output / "tensor_metadata.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    fetch(args.model_dir, args.output, args.revision)
