"""
Category-affinity network for store-layout decision support.

Mirrors a retail-analytics approach: represent product *categories* (aisles)
as nodes, size each node by its sales volume, and connect categories with edges
weighted by how strongly they are associated in customer baskets. Community
detection then groups categories that naturally belong near each other.

Design stance (important, and stated deliberately):
    This is a DECISION-SUPPORT tool, not an automated planogram optimizer.
    The network surfaces structure -- anchors, affinities, natural groupings --
    and a human merchandiser uses that structure to reason about adjacency and
    flow. The final layout is an analytical judgement, not a model output.

Association strength
    Edges use *lift*, the standard market-basket association metric:

        lift(A, B) = P(A and B) / (P(A) * P(B))

    lift > 1  -> categories co-occur MORE than chance (complementary)
    lift = 1  -> independent
    lift < 1  -> co-occur LESS than chance (substitutes / unrelated)

    We keep only edges with lift above a threshold so the graph shows genuine
    complementary relationships, which are what matter for adjacency.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@dataclass
class RetailData:
    order_products: pd.DataFrame  # order_id, product_id, ...
    products: pd.DataFrame        # product_id, product_name, aisle_id, department_id
    aisles: pd.DataFrame          # aisle_id, aisle, department_id
    departments: pd.DataFrame     # department_id, department


def load_data(data_dir: str = "data") -> RetailData:
    import os

    def _read(name):
        return pd.read_csv(os.path.join(data_dir, name))

    return RetailData(
        order_products=_read("order_products.csv"),
        products=_read("products.csv"),
        aisles=_read("aisles.csv"),
        departments=_read("departments.csv"),
    )


# ---------------------------------------------------------------------------
# Category-level baskets
# ---------------------------------------------------------------------------
def build_category_baskets(data: RetailData, level: str = "aisle") -> pd.Series:
    """
    Collapse each order into the SET of categories it contains.

    level: "aisle" (default) or "department" -- the grain of the category node.
    Returns a Series indexed by order_id, each value a frozenset of category ids.
    """
    key = "aisle_id" if level == "aisle" else "department_id"
    merged = data.order_products.merge(
        data.products[["product_id", key]], on="product_id", how="left"
    )
    baskets = (
        merged.groupby("order_id")[key]
        .apply(lambda s: frozenset(s.dropna().astype(int)))
    )
    # drop single-category baskets: they carry no co-occurrence information
    return baskets[baskets.apply(len) >= 2]


def category_sales(data: RetailData, level: str = "aisle") -> pd.Series:
    """Sales volume per category = number of product lines sold (proxy)."""
    key = "aisle_id" if level == "aisle" else "department_id"
    merged = data.order_products.merge(
        data.products[["product_id", key]], on="product_id", how="left"
    )
    return merged.groupby(key).size().rename("sales")


# ---------------------------------------------------------------------------
# Association metrics (market-basket)
# ---------------------------------------------------------------------------
def pairwise_association(baskets: pd.Series) -> pd.DataFrame:
    """
    Compute support, confidence and lift for every co-occurring category pair.

    Returns a long DataFrame: a, b, n_ab, support, lift, jaccard
    (one row per unordered pair, a < b).
    """
    n_orders = len(baskets)
    # single-category counts
    single = {}
    pair = {}
    for s in baskets:
        for c in s:
            single[c] = single.get(c, 0) + 1
        for a, b in itertools.combinations(sorted(s), 2):
            pair[(a, b)] = pair.get((a, b), 0) + 1

    rows = []
    for (a, b), n_ab in pair.items():
        p_a = single[a] / n_orders
        p_b = single[b] / n_orders
        p_ab = n_ab / n_orders
        lift = p_ab / (p_a * p_b) if p_a > 0 and p_b > 0 else 0.0
        # Jaccard over baskets: |A and B| / |A or B|
        jaccard = n_ab / (single[a] + single[b] - n_ab)
        rows.append(
            {
                "a": a,
                "b": b,
                "n_ab": n_ab,
                "support": p_ab,
                "lift": lift,
                "jaccard": jaccard,
            }
        )
    return pd.DataFrame(rows).sort_values("lift", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Graph construction + community detection
# ---------------------------------------------------------------------------
def build_affinity_graph(
    assoc: pd.DataFrame,
    sales: pd.Series,
    labels: dict[int, str],
    min_lift: float = 1.10,
    min_support: float = 0.005,
) -> nx.Graph:
    """
    Build the category-affinity graph.

        node size   -> category sales volume
        edge weight -> lift (association strength), filtered to complements
    """
    g = nx.Graph()
    for cat_id, vol in sales.items():
        g.add_node(
            int(cat_id),
            label=labels.get(int(cat_id), str(cat_id)),
            sales=float(vol),
        )

    kept = assoc[(assoc["lift"] >= min_lift) & (assoc["support"] >= min_support)]
    for _, r in kept.iterrows():
        g.add_edge(
            int(r["a"]),
            int(r["b"]),
            weight=float(r["lift"]),
            support=float(r["support"]),
            jaccard=float(r["jaccard"]),
        )
    # drop isolated nodes (no qualifying association) for a cleaner layout
    g.remove_nodes_from([n for n in list(g.nodes) if g.degree(n) == 0])
    return g


def detect_communities(g: nx.Graph, seed: int = 42) -> dict[int, int]:
    """Louvain community detection on the lift-weighted graph."""
    from networkx.algorithms import community as nx_comm

    comms = nx_comm.louvain_communities(g, weight="weight", seed=seed)
    mapping: dict[int, int] = {}
    for idx, members in enumerate(sorted(comms, key=len, reverse=True)):
        for node in members:
            mapping[node] = idx
    nx.set_node_attributes(g, mapping, "community")
    return mapping


# ---------------------------------------------------------------------------
# Layout-oriented summaries (the analyst-facing output)
# ---------------------------------------------------------------------------
def anchor_categories(g: nx.Graph, top_n: int = 5) -> list[tuple[str, float]]:
    """Highest-sales categories -- the layout anchors a merchandiser builds around."""
    ranked = sorted(
        g.nodes(data=True), key=lambda x: x[1]["sales"], reverse=True
    )
    return [(d["label"], d["sales"]) for _, d in ranked[:top_n]]


def strongest_affinities(g: nx.Graph, top_n: int = 10) -> list[tuple[str, str, float]]:
    """Strongest complementary pairs -- candidates for adjacency."""
    edges = sorted(
        g.edges(data=True), key=lambda x: x[2]["weight"], reverse=True
    )
    out = []
    for u, v, d in edges[:top_n]:
        out.append((g.nodes[u]["label"], g.nodes[v]["label"], d["weight"]))
    return out


def community_summary(g: nx.Graph) -> pd.DataFrame:
    """One row per community: members + total sales, for zoning the floor."""
    rows = {}
    for node, d in g.nodes(data=True):
        c = d.get("community", -1)
        rows.setdefault(c, {"labels": [], "sales": 0.0})
        rows[c]["labels"].append(d["label"])
        rows[c]["sales"] += d["sales"]
    out = pd.DataFrame(
        [
            {
                "community": c,
                "n_categories": len(v["labels"]),
                "total_sales": v["sales"],
                "categories": ", ".join(sorted(v["labels"])),
            }
            for c, v in rows.items()
        ]
    ).sort_values("total_sales", ascending=False)
    return out.reset_index(drop=True)
