"""Inventory data: synthetic generator, CSV loading (with column aliases), and document loading."""
from __future__ import annotations

import csv
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from . import SYNTHETIC_LABEL

DATA_DIR = Path(__file__).resolve().parent / "data"
SYNTHETIC_CSV = DATA_DIR / "synthetic_inventory_5200.csv"
SYNTHETIC_DOCS_DIR = DATA_DIR / "synthetic_documents"

CANONICAL_COLUMNS = [
    "item_id", "name", "description", "category", "supplier",
    "quantity", "reorder_level", "unit_price", "warehouse", "stock_status", "data_source",
]

# Accepted alternative header names (lower-cased) -> canonical name.
COLUMN_ALIASES = {
    "id": "item_id", "sku": "item_id", "item_sku": "item_id", "product_id": "item_id",
    "item_name": "name", "product_name": "name", "title": "name", "product": "name",
    "desc": "description", "details": "description", "item_description": "description",
    "cat": "category", "type": "category", "product_category": "category",
    "vendor": "supplier", "manufacturer": "supplier", "supplier_name": "supplier",
    "qty": "quantity", "stock": "quantity", "stock_quantity": "quantity", "on_hand": "quantity",
    "reorder_point": "reorder_level", "min_stock": "reorder_level",
    "price": "unit_price", "cost": "unit_price", "unit_cost": "unit_price",
    "location": "warehouse", "warehouse_location": "warehouse",
    "status": "stock_status", "availability": "stock_status",
    "source": "data_source", "is_synthetic": "data_source",
}


@dataclass
class InventoryItem:
    item_id: str
    name: str
    description: str = ""
    category: str = ""
    supplier: str = ""
    quantity: int = 0
    reorder_level: int = 0
    unit_price: float = 0.0
    warehouse: str = ""
    stock_status: str = ""
    data_source: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def is_synthetic(self) -> bool:
        return "synthetic" in (self.data_source or "").lower() or self.item_id.startswith("SYN-")

    def searchable_text(self) -> str:
        return " ".join(
            p for p in [self.name, self.description, self.category, self.supplier, self.warehouse] if p
        )


def compute_stock_status(quantity: int, reorder_level: int) -> str:
    if quantity <= 0:
        return "out_of_stock"
    if quantity <= reorder_level:
        return "low_stock"
    return "in_stock"


# --------------------------------------------------------------------------- synthetic data
# All names below are invented. Suppliers are fictional companies.
CATEGORIES: dict[str, dict] = {
    "Electronics": {
        "products": ["Wireless Mouse", "Mechanical Keyboard", "USB-C Hub", "LED Monitor", "Webcam", "Bluetooth Speaker", "HDMI Cable", "Power Bank"],
        "desc": "electronic device for office workstations and computer setups",
        "price": (8.0, 320.0),
    },
    "Office Supplies": {
        "products": ["Ballpoint Pen", "Sticky Notes", "Stapler", "File Folder", "Whiteboard Marker", "Paper Clip Box", "Desk Organizer", "Notebook"],
        "desc": "stationery and office supply for everyday desk work and filing",
        "price": (1.0, 45.0),
    },
    "Packaging": {
        "products": ["Corrugated Box", "Bubble Wrap Roll", "Packing Tape", "Poly Mailer", "Stretch Film", "Foam Sheet", "Shipping Label Roll", "Void Fill Peanuts"],
        "desc": "packaging material for shipping, wrapping and protecting parcels",
        "price": (2.0, 90.0),
    },
    "Safety Equipment": {
        "products": ["Safety Gloves", "Hard Hat", "Safety Goggles", "Hi-Vis Vest", "Ear Protection", "Respirator Mask", "First Aid Kit", "Fire Extinguisher"],
        "desc": "personal protective safety equipment for warehouse and site workers",
        "price": (4.0, 180.0),
    },
    "Cleaning Supplies": {
        "products": ["Floor Cleaner", "Microfiber Cloth", "Mop Head", "Disinfectant Spray", "Trash Bags", "Glass Cleaner", "Scrub Brush", "Paper Towels"],
        "desc": "cleaning and janitorial supply for facility hygiene and sanitation",
        "price": (1.5, 60.0),
    },
    "Tools": {
        "products": ["Cordless Drill", "Claw Hammer", "Screwdriver Set", "Tape Measure", "Adjustable Wrench", "Utility Knife", "Pliers", "Socket Set"],
        "desc": "hand or power tool for maintenance, repair and assembly jobs",
        "price": (5.0, 250.0),
    },
    "Furniture": {
        "products": ["Office Chair", "Standing Desk", "Bookshelf", "Filing Cabinet", "Conference Table", "Stool", "Monitor Stand", "Lounge Sofa"],
        "desc": "office furniture for seating, desks and workspace furnishing",
        "price": (35.0, 900.0),
    },
    "Networking": {
        "products": ["Ethernet Switch", "Wi-Fi Router", "Cat6 Cable", "Patch Panel", "Network Adapter", "Fiber Transceiver", "Rack Shelf", "PoE Injector"],
        "desc": "networking hardware for connecting computers, servers and internet links",
        "price": (6.0, 650.0),
    },
    "Breakroom": {
        "products": ["Coffee Beans", "Tea Bags", "Paper Cups", "Bottled Water Case", "Snack Mix", "Sugar Packets", "Napkins", "Oat Milk Carton"],
        "desc": "breakroom and pantry consumable for staff refreshments",
        "price": (2.0, 70.0),
    },
    "Lighting": {
        "products": ["LED Bulb", "Desk Lamp", "Flood Light", "Tube Light", "Motion Sensor Light", "Emergency Exit Light", "Track Light", "Light Panel"],
        "desc": "lighting fixture or lamp for illuminating rooms, aisles and work areas",
        "price": (3.0, 210.0),
    },
}

ADJECTIVES = ["Compact", "Heavy-Duty", "Premium", "Eco", "Standard", "Pro", "Basic", "Industrial", "Portable", "Deluxe"]
VARIANTS = ["Black", "White", "Blue", "Silver", "Large", "Small", "Medium", "Red", "Green", "Grey"]
SUPPLIERS = [
    "Northwind Supply Co", "Bluepeak Distributors", "Cedarline Wholesale", "Ironvale Trading",
    "Sunhollow Goods", "Maplecrest Logistics", "Quarrystone Merchants", "Larkfield Partners",
]
WAREHOUSES = ["WH-North", "WH-South", "WH-East", "WH-West"]


def generate_synthetic_inventory(n: int = 5200, seed: int = 42) -> list[InventoryItem]:
    """Deterministically generate n synthetic inventory items (>= 5000 recommended)."""
    rng = random.Random(seed)
    cats = list(CATEGORIES)
    items: list[InventoryItem] = []
    for i in range(1, n + 1):
        cat = cats[(i - 1) % len(cats)]
        spec = CATEGORIES[cat]
        product = rng.choice(spec["products"])
        adj = rng.choice(ADJECTIVES)
        variant = rng.choice(VARIANTS)
        model = f"M{rng.randint(100, 999)}"
        name = f"{adj} {product} {variant} {model}"
        supplier = rng.choice(SUPPLIERS)
        qty = rng.choice([0, 0] + list(range(1, 12)) + list(range(12, 500)))
        reorder = rng.randint(8, 40)
        lo, hi = spec["price"]
        price = round(rng.uniform(lo, hi), 2)
        wh = rng.choice(WAREHOUSES)
        desc = (
            f"{adj.lower()} {product.lower()} in {variant.lower()}, model {model}. "
            f"A {spec['desc']}. Supplied by {supplier}."
        )
        items.append(
            InventoryItem(
                item_id=f"SYN-{i:05d}",
                name=name,
                description=desc,
                category=cat,
                supplier=supplier,
                quantity=qty,
                reorder_level=reorder,
                unit_price=price,
                warehouse=wh,
                stock_status=compute_stock_status(qty, reorder),
                data_source="synthetic",
            )
        )
    return items


SYNTHETIC_DOCUMENTS: dict[str, str] = {
    "synthetic_reorder_policy.md": """# SYNTHETIC DOCUMENT - Inventory Reorder Policy

This document is synthetic demo content.

Stock status rules: an item with quantity 0 is marked out_of_stock. An item whose quantity is at or below its reorder_level is marked low_stock. All other items are in_stock.

Low stock items should be reordered within 3 business days. Out of stock items should be reordered within 1 business day. The default reorder quantity is twice the reorder_level.

Warehouse managers review the low_stock report every Monday morning.
""",
    "synthetic_supplier_terms.md": """# SYNTHETIC DOCUMENT - Supplier Terms Overview

This document is synthetic demo content with fictional suppliers.

Standard supplier lead time is 7 calendar days for domestic orders. Returns of unopened goods are accepted within 30 days of delivery. Damaged goods must be reported within 48 hours of delivery.

Bulk orders above 200 units receive a 5 percent discount from all suppliers.
""",
    "synthetic_warehouse_guide.md": """# SYNTHETIC DOCUMENT - Warehouse Layout Guide

This document is synthetic demo content.

The inventory is stored across four warehouses: WH-North, WH-South, WH-East and WH-West. Safety Equipment is stored in clearly marked zones in every warehouse. Fragile Electronics and Lighting items are kept on padded shelving.
""",
}


def write_synthetic_dataset(path: Path = SYNTHETIC_CSV, n: int = 5200, seed: int = 42, overwrite: bool = False) -> Path:
    """Write the synthetic CSV (and synthetic documents). Never overwrites unless overwrite=True."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or overwrite:
        items = generate_synthetic_inventory(n=n, seed=seed)
        with path.open("w", newline="", encoding="utf-8") as fh:
            fh.write(f"# {SYNTHETIC_LABEL}\n")
            writer = csv.DictWriter(fh, fieldnames=CANONICAL_COLUMNS)
            writer.writeheader()
            for it in items:
                writer.writerow({c: getattr(it, c) for c in CANONICAL_COLUMNS})
    SYNTHETIC_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for fname, text in SYNTHETIC_DOCUMENTS.items():
        p = SYNTHETIC_DOCS_DIR / fname
        if not p.exists():
            p.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- loading
def _normalize_header(h: str) -> str:
    key = h.strip().lower().replace(" ", "_").replace("-", "_")
    if key in CANONICAL_COLUMNS:
        return key
    return COLUMN_ALIASES.get(key, key)


def _to_int(v, default=0) -> int:
    try:
        return int(float(str(v).strip()))
    except (TypeError, ValueError):
        return default


def _to_float(v, default=0.0) -> float:
    try:
        return float(str(v).replace("$", "").replace(",", "").strip())
    except (TypeError, ValueError):
        return default


def load_inventory_csv(path: str | Path) -> list[InventoryItem]:
    """Load inventory records from a CSV. Comment lines starting with '#' are skipped.
    Headers are matched case-insensitively, with common aliases (sku, price, vendor, ...)."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as fh:
        lines = [ln for ln in fh if not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    if not reader.fieldnames:
        raise ValueError(f"{path}: no header row found")
    header_map = {h: _normalize_header(h) for h in reader.fieldnames}
    if "name" not in header_map.values():
        raise ValueError(f"{path}: could not find a name column (accepted: name, item_name, product_name, title)")
    items: list[InventoryItem] = []
    for idx, raw in enumerate(reader, start=1):
        row: dict = {}
        extra: dict = {}
        for h, v in raw.items():
            if h is None:
                continue
            canon = header_map.get(h, h)
            if canon in CANONICAL_COLUMNS:
                row.setdefault(canon, v)
            else:
                extra[canon] = v
        qty = _to_int(row.get("quantity"))
        reorder = _to_int(row.get("reorder_level"))
        status = (row.get("stock_status") or "").strip().lower().replace(" ", "_")
        if status not in {"in_stock", "low_stock", "out_of_stock"}:
            status = compute_stock_status(qty, reorder) if "quantity" in row else (status or "unknown")
        items.append(
            InventoryItem(
                item_id=(row.get("item_id") or f"ROW-{idx:05d}").strip(),
                name=(row.get("name") or "").strip(),
                description=(row.get("description") or "").strip(),
                category=(row.get("category") or "").strip(),
                supplier=(row.get("supplier") or "").strip(),
                quantity=qty,
                reorder_level=reorder,
                unit_price=_to_float(row.get("unit_price")),
                warehouse=(row.get("warehouse") or "").strip(),
                stock_status=status,
                data_source=(row.get("data_source") or "").strip(),
                extra=extra,
            )
        )
    return items


def resolve_inventory_path(csv_path: str | Path | None = None) -> Path:
    """Choose the inventory CSV: explicit path > data/inventory.csv (e.g. from DataForge) >
    any non-synthetic CSV in data/ > the bundled synthetic dataset (generated if missing)."""
    if csv_path:
        p = Path(csv_path)
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    project_data = DATA_DIR.parent.parent / "data"
    for d in (project_data, DATA_DIR):
        cand = d / "inventory.csv"
        if cand.exists():
            return cand
    if project_data.is_dir():
        others = sorted(p for p in project_data.glob("*.csv") if "synthetic" not in p.name.lower())
        if others:
            return others[0]
    if not SYNTHETIC_CSV.exists():
        write_synthetic_dataset()
    return SYNTHETIC_CSV


def load_text_documents(docs_dir: str | Path | None = None) -> list[tuple[str, str]]:
    """Load .md/.txt documents as (filename, text) pairs. Defaults to the synthetic docs."""
    if docs_dir is None:
        project_docs = DATA_DIR.parent.parent / "documents"
        docs_dir = project_docs if project_docs.is_dir() else SYNTHETIC_DOCS_DIR
    docs_dir = Path(docs_dir)
    if not docs_dir.is_dir():
        return []
    out = []
    for p in sorted(docs_dir.iterdir()):
        if p.suffix.lower() in {".md", ".txt"} and p.is_file():
            out.append((p.name, p.read_text(encoding="utf-8")))
    return out


def dataset_is_synthetic(items: Iterable[InventoryItem], path: str | Path | None = None) -> bool:
    items = list(items)
    if path and "synthetic" in Path(path).name.lower():
        return True
    return bool(items) and all(it.is_synthetic for it in items)
