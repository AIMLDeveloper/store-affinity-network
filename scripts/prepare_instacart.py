"""
Prepare the real Instacart Online Grocery dataset for this project.

The analysis code expects four CSVs in a data directory:
    products.csv, aisles.csv, departments.csv, order_products.csv

The public Instacart dataset ("Instacart Online Grocery Shopping Dataset 2017",
available on Kaggle) already ships products.csv, aisles.csv and departments.csv
in exactly the right shape. It splits order contents across two files:
    order_products__prior.csv
    order_products__train.csv
each with columns: order_id, product_id, add_to_cart_order, reordered

This script concatenates those two into the single order_products.csv this
project uses, optionally subsampling orders so the graph stays readable and
the run stays fast.

Usage
    # after downloading + unzipping the Kaggle files into ./instacart_raw/
    python scripts/prepare_instacart.py \
        --raw instacart_raw --out data --sample-orders 50000

Note: this repo does NOT download the data for you (it is large and requires a
Kaggle account). Download it manually, then point --raw at the folder.
"""
from __future__ import annotations

import argparse
import os

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare real Instacart data")
    ap.add_argument("--raw", required=True, help="folder with unzipped Instacart CSVs")
    ap.add_argument("--out", default="data", help="output data directory")
    ap.add_argument(
        "--sample-orders",
        type=int,
        default=50000,
        help="randomly keep this many orders (0 = keep all)",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # the three dimension tables pass straight through
    for name in ("products.csv", "aisles.csv", "departments.csv"):
        src = os.path.join(args.raw, name)
        if not os.path.exists(src):
            raise FileNotFoundError(f"missing {src} — check --raw path")
        pd.read_csv(src).to_csv(os.path.join(args.out, name), index=False)

    # concatenate prior + train order contents
    parts = []
    for name in ("order_products__prior.csv", "order_products__train.csv"):
        p = os.path.join(args.raw, name)
        if os.path.exists(p):
            parts.append(pd.read_csv(p))
    if not parts:
        raise FileNotFoundError(
            "no order_products__prior.csv / __train.csv found in --raw"
        )
    order_products = pd.concat(parts, ignore_index=True)

    if args.sample_orders and args.sample_orders > 0:
        unique_orders = order_products["order_id"].drop_duplicates()
        keep = unique_orders.sample(
            n=min(args.sample_orders, len(unique_orders)),
            random_state=args.seed,
        )
        order_products = order_products[order_products["order_id"].isin(keep)]

    order_products.to_csv(os.path.join(args.out, "order_products.csv"), index=False)

    print(f"Prepared real Instacart data in {args.out}/")
    print(f"  order_products: {len(order_products):,} rows "
          f"({order_products['order_id'].nunique():,} orders)")


if __name__ == "__main__":
    main()
