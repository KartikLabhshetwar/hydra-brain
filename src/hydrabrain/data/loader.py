"""Typed loader and deterministic dev/held-out split for Salesforce/HERB."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hydrabrain.config import DATA_DIR

# Stratified 6-dev / 24-held-out split (hydrabrain-herb-split-v1: 1 per org x 2 per subtype)
DEV_PRODUCTS: tuple[str, ...] = (
    "ActionGenie",
    "ContextForce",
    "LeadForce",
    "MonitorForce",
    "PersonalizeForce",
    "VizForce",
)


def load_metadata(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    return {
        "employees": json.loads((data_dir / "metadata" / "employee.json").read_text()),
        "customers": json.loads((data_dir / "metadata" / "customers_data.json").read_text()),
        "salesforce_team": json.loads((data_dir / "metadata" / "salesforce_team.json").read_text()),
    }


def list_products(data_dir: Path = DATA_DIR) -> list[str]:
    return sorted(p.stem for p in (data_dir / "products").glob("*.json"))


def resolve_split(split: str, data_dir: Path = DATA_DIR) -> list[str]:
    all_prods = list_products(data_dir)
    if split == "dev":
        return [p for p in DEV_PRODUCTS if p in all_prods]
    if split == "held_out":
        return [p for p in all_prods if p not in DEV_PRODUCTS]
    if split == "all":
        return all_prods
    if split in all_prods:
        return [split]
    raise ValueError(f"Unknown split or product: {split!r}")


def load_product(product_name: str, data_dir: Path = DATA_DIR) -> dict[str, Any]:
    path = data_dir / "products" / f"{product_name}.json"
    if not path.exists():
        raise FileNotFoundError(f"HERB product not found: {path}")
    return json.loads(path.read_text())
