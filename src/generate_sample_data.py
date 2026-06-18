"""
Generate a small, realistic, Instacart-structured sample dataset.

This lets the repo run end-to-end with ZERO external downloads. The schema
intentionally mirrors the public Instacart Online Grocery dataset so you can
swap in the real files (see README -> "Using the real Instacart data") without
changing any analysis code.

Tables produced (CSV, written to data/):
    products.csv      product_id, product_name, aisle_id, department_id
    aisles.csv        aisle_id, aisle
    departments.csv   department_id, department
    order_products.csv  order_id, product_id, add_to_cart_order, reordered

The generator builds baskets with planted cross-category affinities (e.g.
pasta <-> pasta sauce, chips <-> dips, baby food <-> diapers) so the downstream
network analysis surfaces structure that is interpretable and defensible,
rather than random noise.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd

RNG_SEED = 42


# --- Department / aisle taxonomy (a trimmed mirror of Instacart's) -----------
DEPARTMENTS = {
    1: "produce",
    2: "dairy eggs",
    3: "beverages",
    4: "snacks",
    5: "pantry",
    6: "frozen",
    7: "babies",
    8: "household",
    9: "bakery",
    10: "meat seafood",
}

# aisle_id -> (aisle_name, department_id)
AISLES = {
    1: ("fresh vegetables", 1),
    2: ("fresh fruits", 1),
    3: ("packaged cheese", 2),
    4: ("milk", 2),
    5: ("yogurt", 2),
    6: ("soft drinks", 3),
    7: ("water seltzer", 3),
    8: ("coffee", 3),
    9: ("chips pretzels", 4),
    10: ("crackers", 4),
    11: ("ice cream", 6),
    12: ("frozen meals", 6),
    13: ("pasta", 5),
    14: ("pasta sauce", 5),
    15: ("baking ingredients", 5),
    16: ("cereal", 5),
    17: ("baby food formula", 7),
    18: ("diapers wipes", 7),
    19: ("dish detergent", 8),
    20: ("paper products", 8),
    21: ("bread", 9),
    22: ("poultry", 10),
    23: ("beef", 10),
    24: ("dips spreads", 4),
}

# A handful of named products per aisle keeps the graph readable.
PRODUCTS_PER_AISLE = 4

# Planted affinities: pairs of aisle_ids that co-occur more than chance.
# (these are the relationships the analysis SHOULD recover)
PLANTED_PAIRS = [
    (13, 14, 0.65),  # pasta <-> pasta sauce
    (9, 24, 0.55),   # chips <-> dips
    (17, 18, 0.60),  # baby food <-> diapers
    (4, 16, 0.50),   # milk <-> cereal
    (21, 3, 0.40),   # bread <-> packaged cheese
    (19, 20, 0.45),  # dish detergent <-> paper products
    (22, 1, 0.35),   # poultry <-> fresh vegetables
    (8, 9, 0.30),    # coffee <-> chips (browse association)
]


@dataclass
class Catalog:
    products: pd.DataFrame
    aisles: pd.DataFrame
    departments: pd.DataFrame


def build_catalog() -> Catalog:
    departments = pd.DataFrame(
        [{"department_id": k, "department": v} for k, v in DEPARTMENTS.items()]
    )
    aisles = pd.DataFrame(
        [
            {"aisle_id": aid, "aisle": name, "department_id": dept}
            for aid, (name, dept) in AISLES.items()
        ]
    )

    rows = []
    pid = 1
    for aid, (name, dept) in AISLES.items():
        for n in range(PRODUCTS_PER_AISLE):
            rows.append(
                {
                    "product_id": pid,
                    "product_name": f"{name} item {n + 1}",
                    "aisle_id": aid,
                    "department_id": dept,
                }
            )
            pid += 1
    products = pd.DataFrame(rows)
    return Catalog(products=products, aisles=aisles, departments=departments)


def _aisle_to_products(catalog: Catalog) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for aid, grp in catalog.products.groupby("aisle_id"):
        out[aid] = grp["product_id"].tolist()
    return out


def generate_orders(
    catalog: Catalog,
    n_orders: int = 6000,
    avg_basket: float = 7.0,
) -> pd.DataFrame:
    """Generate order_products rows with planted cross-aisle affinities."""
    rng = random.Random(RNG_SEED)
    np_rng = np.random.default_rng(RNG_SEED)

    aisle_products = _aisle_to_products(catalog)
    all_aisles = list(aisle_products.keys())

    # base popularity weights per aisle (some aisles are simply more common)
    pop = np_rng.uniform(0.5, 1.5, size=len(all_aisles))
    aisle_weight = dict(zip(all_aisles, pop))

    planted = {}
    for a, b, p in PLANTED_PAIRS:
        planted.setdefault(a, []).append((b, p))
        planted.setdefault(b, []).append((a, p))

    records = []
    for order_id in range(1, n_orders + 1):
        basket_size = max(1, int(np_rng.poisson(avg_basket)))
        chosen_aisles: set[int] = set()

        # seed aisle weighted by popularity
        seed = rng.choices(all_aisles, weights=[aisle_weight[a] for a in all_aisles])[0]
        chosen_aisles.add(seed)

        # grow basket: with some probability pull in a planted partner aisle
        attempts = 0
        while len(chosen_aisles) < basket_size and attempts < basket_size * 3:
            attempts += 1
            anchor = rng.choice(list(chosen_aisles))
            if anchor in planted and rng.random() < 0.7:
                partner, p = rng.choices(
                    planted[anchor],
                    weights=[w for _, w in planted[anchor]],
                )[0]
                if rng.random() < p:
                    chosen_aisles.add(partner)
                    continue
            # otherwise a popularity-weighted random aisle
            cand = rng.choices(
                all_aisles, weights=[aisle_weight[a] for a in all_aisles]
            )[0]
            chosen_aisles.add(cand)

        # pick 1-2 products from each chosen aisle
        cart_order = 1
        for aid in chosen_aisles:
            k = 1 if rng.random() < 0.7 else 2
            prods = rng.sample(
                aisle_products[aid], k=min(k, len(aisle_products[aid]))
            )
            for prod in prods:
                records.append(
                    {
                        "order_id": order_id,
                        "product_id": prod,
                        "add_to_cart_order": cart_order,
                        "reordered": int(rng.random() < 0.6),
                    }
                )
                cart_order += 1

    return pd.DataFrame(records)


def main(out_dir: str = "data", n_orders: int = 6000) -> None:
    os.makedirs(out_dir, exist_ok=True)
    catalog = build_catalog()
    orders = generate_orders(catalog, n_orders=n_orders)

    catalog.products.to_csv(os.path.join(out_dir, "products.csv"), index=False)
    catalog.aisles.to_csv(os.path.join(out_dir, "aisles.csv"), index=False)
    catalog.departments.to_csv(
        os.path.join(out_dir, "departments.csv"), index=False
    )
    orders.to_csv(os.path.join(out_dir, "order_products.csv"), index=False)

    print(f"Wrote sample data to {out_dir}/")
    print(f"  products:       {len(catalog.products):>6} rows")
    print(f"  aisles:         {len(catalog.aisles):>6} rows")
    print(f"  departments:    {len(catalog.departments):>6} rows")
    print(f"  order_products: {len(orders):>6} rows "
          f"({orders['order_id'].nunique()} orders)")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Generate sample Instacart-style data")
    ap.add_argument("--out", default="data", help="output directory")
    ap.add_argument("--orders", type=int, default=6000, help="number of orders")
    args = ap.parse_args()
    main(out_dir=args.out, n_orders=args.orders)
