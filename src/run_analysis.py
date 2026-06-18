"""
Run the full category-affinity analysis and write decision-support outputs.

Usage
    python src/run_analysis.py                      # aisle-level, sample data
    python src/run_analysis.py --level department   # coarser grouping
    python src/run_analysis.py --data data --min-lift 1.15

Outputs (written to outputs/)
    affinity_network.png   the annotated graph
    associations.csv       every co-occurring pair with support / lift / jaccard
    communities.csv        suggested floor zones with member categories
    layout_brief.md        a human-readable merchandiser brief
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from affinity_network import (
    anchor_categories,
    build_affinity_graph,
    build_category_baskets,
    category_sales,
    community_summary,
    detect_communities,
    load_data,
    pairwise_association,
    strongest_affinities,
)
from visualize import plot_affinity_network


def category_labels(data, level: str) -> dict[int, str]:
    if level == "aisle":
        return dict(zip(data.aisles["aisle_id"], data.aisles["aisle"]))
    return dict(zip(data.departments["department_id"], data.departments["department"]))


def write_layout_brief(
    path: str,
    level: str,
    anchors,
    affinities,
    communities: pd.DataFrame,
) -> None:
    lines = []
    lines.append(f"# Store-layout brief — category affinity ({level} level)\n")
    lines.append(
        "_Decision-support output. The network surfaces structure; final "
        "adjacency and flow remain a merchandiser judgement._\n"
    )

    lines.append("## Anchor categories (build the floor around these)\n")
    for label, vol in anchors:
        lines.append(f"- **{label}** — sales volume {vol:,.0f}")
    lines.append("")

    lines.append("## Strongest affinities (candidate adjacencies)\n")
    for a, b, lift in affinities:
        lines.append(f"- **{a}** ↔ **{b}** — lift {lift:.2f}")
    lines.append("")

    lines.append("## Suggested zones (natural communities)\n")
    for _, r in communities.iterrows():
        lines.append(
            f"- **Zone {int(r['community'])}** "
            f"({int(r['n_categories'])} categories, sales {r['total_sales']:,.0f}): "
            f"{r['categories']}"
        )
    lines.append("")

    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description="Category-affinity layout analysis")
    ap.add_argument("--data", default="data", help="data directory")
    ap.add_argument("--out", default="outputs", help="output directory")
    ap.add_argument("--level", choices=["aisle", "department"], default="aisle")
    ap.add_argument("--min-lift", type=float, default=1.10)
    ap.add_argument("--min-support", type=float, default=0.005)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    data = load_data(args.data)
    labels = category_labels(data, args.level)

    baskets = build_category_baskets(data, level=args.level)
    sales = category_sales(data, level=args.level)
    assoc = pairwise_association(baskets)

    g = build_affinity_graph(
        assoc, sales, labels,
        min_lift=args.min_lift, min_support=args.min_support,
    )
    detect_communities(g)

    # named association table for export
    assoc_named = assoc.copy()
    assoc_named["a_label"] = assoc_named["a"].map(labels)
    assoc_named["b_label"] = assoc_named["b"].map(labels)
    assoc_named = assoc_named[
        ["a_label", "b_label", "n_ab", "support", "lift", "jaccard"]
    ]

    comms = community_summary(g)
    anchors = anchor_categories(g)
    affinities = strongest_affinities(g)

    # write outputs
    assoc_named.to_csv(os.path.join(args.out, "associations.csv"), index=False)
    comms.to_csv(os.path.join(args.out, "communities.csv"), index=False)
    img = plot_affinity_network(g, out_path=os.path.join(args.out, "affinity_network.png"))
    write_layout_brief(
        os.path.join(args.out, "layout_brief.md"),
        args.level, anchors, affinities, comms,
    )

    # console summary
    print(f"\nCategory-affinity analysis ({args.level} level)")
    print(f"  nodes: {g.number_of_nodes()}   edges: {g.number_of_edges()}   "
          f"communities: {comms.shape[0]}")
    print("\nTop affinities (lift):")
    for a, b, lift in affinities[:6]:
        print(f"  {a:>22}  <->  {b:<22}  lift {lift:.2f}")
    print(f"\nOutputs written to {args.out}/")
    print("  affinity_network.png, associations.csv, communities.csv, layout_brief.md")


if __name__ == "__main__":
    main()
