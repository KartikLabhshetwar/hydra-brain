"""Download the public Salesforce/HERB benchmark dataset from HuggingFace."""

from __future__ import annotations

import concurrent.futures
import json
import urllib.request
from pathlib import Path

from hydrabrain.config import DATA_DIR

HF_BASE = "https://huggingface.co/datasets/Salesforce/HERB/resolve/main"
HF_PRODUCTS_API = "https://huggingface.co/api/datasets/Salesforce/HERB/tree/main/products"
METADATA_FILES = [
    "metadata/employee.json",
    "metadata/customers_data.json",
    "metadata/salesforce_team.json",
]


def list_remote_product_files() -> list[str]:
    with urllib.request.urlopen(HF_PRODUCTS_API, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    return sorted(item["path"] for item in items if item["path"].endswith(".json"))


def download_herb(target_dir: Path = DATA_DIR, max_workers: int = 8) -> dict[str, int]:
    (target_dir / "metadata").mkdir(parents=True, exist_ok=True)
    (target_dir / "products").mkdir(parents=True, exist_ok=True)
    product_files = list_remote_product_files()
    all_files = METADATA_FILES + product_files

    def _fetch(rel_path: str) -> tuple[str, int]:
        dst = target_dir / rel_path
        if dst.exists() and dst.stat().st_size > 100:
            return rel_path, dst.stat().st_size
        urllib.request.urlretrieve(f"{HF_BASE}/{rel_path}", dst)
        return rel_path, dst.stat().st_size

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_fetch, all_files))

    total_bytes = sum(sz for _, sz in results)
    print(f"HERB ready in {target_dir}: {len(results)} files ({total_bytes / (1024 * 1024):.2f} MB)")
    return {"files": len(results), "bytes": total_bytes, "products": len(product_files)}


if __name__ == "__main__":
    download_herb()
