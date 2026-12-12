"""
Reliable local model downloader for NeuralTrace using streaming HTTP requests.
Downloads complete pretrained model weights, tokenizer, and config files into a local directory
for strictly offline execution across sessions.
"""

import os
import sys
import time
import argparse
import requests
from huggingface_hub import HfApi, hf_hub_url


DEFAULT_MODELS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "models")
)


def download_hf_repo(repo_id: str, models_dir: str = DEFAULT_MODELS_DIR) -> str:
    safe_name = repo_id.replace("/", "--")
    target_dir = os.path.join(models_dir, safe_name)
    os.makedirs(target_dir, exist_ok=True)

    api = HfApi()
    info = api.model_info(repo_id=repo_id, files_metadata=True)
    siblings = info.siblings or []

    print(f"Downloading {repo_id} ({len(siblings)} files) -> {target_dir}", flush=True)
    for idx, sib in enumerate(siblings, start=1):
        rel_path = sib.rfilename
        if rel_path.startswith(".") and rel_path != ".gitattributes":
            continue
        dest_path = os.path.join(target_dir, rel_path.replace("/", os.sep))
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)

        expected_size = sib.size
        if os.path.exists(dest_path) and expected_size is not None:
            if os.path.getsize(dest_path) == expected_size:
                print(f"  [{idx}/{len(siblings)}] {rel_path} (cached, {expected_size:,} bytes)", flush=True)
                continue

        url = hf_hub_url(repo_id=repo_id, filename=rel_path)
        part_path = dest_path + ".part"
        existing_bytes = os.path.getsize(part_path) if os.path.exists(part_path) else 0
        headers = {"Range": f"bytes={existing_bytes}-"} if existing_bytes > 0 else {}

        t0 = time.perf_counter()
        with requests.get(url, stream=True, headers=headers, timeout=60) as resp:
            if resp.status_code == 416:
                # Already complete
                os.replace(part_path, dest_path)
                continue
            resp.raise_for_status()
            mode = "ab" if (resp.status_code == 206 and existing_bytes > 0) else "wb"
            downloaded = existing_bytes if mode == "ab" else 0
            total = expected_size or int(resp.headers.get("Content-Length", 0))
            last_report = downloaded

            with open(part_path, mode) as f:
                for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 5_000_000 and (downloaded - last_report >= 50_000_000 or downloaded == total):
                        pct = (downloaded / total) * 100 if total else 0
                        mb = downloaded / 1e6
                        tot_mb = total / 1e6
                        elapsed = max(time.perf_counter() - t0, 0.01)
                        speed = (downloaded - (existing_bytes if mode == "ab" else 0)) / 1e6 / elapsed
                        print(f"  [{idx}/{len(siblings)}] {rel_path}: {mb:.1f}/{tot_mb:.1f} MB ({pct:.1f}%) @ {speed:.1f} MB/s", flush=True)
                        last_report = downloaded

        if expected_size is not None and os.path.getsize(part_path) != expected_size:
            raise RuntimeError(
                f"Size mismatch for {rel_path}: got {os.path.getsize(part_path)}, expected {expected_size}"
            )
        os.replace(part_path, dest_path)
        print(f"  [{idx}/{len(siblings)}] {rel_path} complete ({os.path.getsize(dest_path):,} bytes)", flush=True)

    return target_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", default=["Qwen/Qwen2.5-1.5B-Instruct"])
    parser.add_argument("--dir", default=DEFAULT_MODELS_DIR)
    args = parser.parse_args()
    for m in args.models:
        path = download_hf_repo(m, args.dir)
        print(f"Ready: {m} at {path}", flush=True)
