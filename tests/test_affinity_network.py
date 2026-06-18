"""
Tests for the category-affinity engine.

Run:  pytest -q     (from the project root)

These tests validate the analytical core, not the plotting. They use a tiny
hand-built dataset where the correct answers are known, plus a sanity check
that the planted affinities in the sample generator are actually recovered.
"""
import sys
import os

import pandas as pd

try:
    import pytest
except ImportError:  # allow running without pytest installed
    class _PytestShim:
        @staticmethod
        def skip(msg):
            raise SystemExit(0)

    pytest = _PytestShim()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from affinity_network import (  # noqa: E402
    RetailData,
    build_affinity_graph,
    build_category_baskets,
    category_sales,
    detect_communities,
    pairwise_association,
)


def _toy_data():
    """A small market where aisles 1 and 2 are genuine complements.

    Aisles 1 and 2 co-occur in 3 of 10 baskets but each is otherwise
    uncommon, so P(1 and 2) >> P(1) * P(2) and lift(1,2) > 1. Aisles 3, 4, 5
    form unrelated 'noise' baskets that keep the marginals moderate. Aisle 5
    never co-occurs strongly with 1 or 2.
    """
    rows = []

    def add(oid, aisle_ids):
        for a in aisle_ids:
            rows.append({"order_id": oid, "product_id": a * 10})

    add(1, [1, 2]); add(2, [1, 2]); add(3, [1, 2])   # complements
    add(4, [1, 3]); add(5, [2, 4])                    # each apart once
    add(6, [3, 4]); add(7, [3, 4]); add(8, [3, 4])    # noise
    add(9, [3, 5]); add(10, [4, 5])                   # noise

    order_products = pd.DataFrame(rows)
    products = pd.DataFrame(
        {
            "product_id": [10, 20, 30, 40, 50],
            "product_name": list("abcde"),
            "aisle_id": [1, 2, 3, 4, 5],
            "department_id": [1, 1, 2, 2, 2],
        }
    )
    aisles = pd.DataFrame(
        {
            "aisle_id": [1, 2, 3, 4, 5],
            "aisle": list("ABCDE"),
            "department_id": [1, 1, 2, 2, 2],
        }
    )
    departments = pd.DataFrame(
        {"department_id": [1, 2], "department": ["d1", "d2"]}
    )
    return RetailData(order_products, products, aisles, departments)


def test_baskets_drop_singletons():
    data = _toy_data()
    baskets = build_category_baskets(data, level="aisle")
    # all 10 toy orders have >= 2 categories
    assert len(baskets) == 10
    assert all(len(b) >= 2 for b in baskets)


def test_lift_above_one_for_complements():
    data = _toy_data()
    baskets = build_category_baskets(data, level="aisle")
    assoc = pairwise_association(baskets)
    # aisles 1 and 2 are complements -> lift clearly above 1
    row = assoc[(assoc["a"] == 1) & (assoc["b"] == 2)].iloc[0]
    assert row["lift"] > 1.5


def test_graph_filters_weak_edges():
    data = _toy_data()
    baskets = build_category_baskets(data, level="aisle")
    assoc = pairwise_association(baskets)
    sales = category_sales(data, level="aisle")
    labels = dict(zip(data.aisles["aisle_id"], data.aisles["aisle"]))
    g = build_affinity_graph(assoc, sales, labels, min_lift=1.50, min_support=0.0)
    # only the strong (1,2) complement survives a 1.5 lift threshold
    assert g.has_edge(1, 2)
    assert not g.has_edge(4, 5)


def test_communities_assigned():
    data = _toy_data()
    baskets = build_category_baskets(data, level="aisle")
    assoc = pairwise_association(baskets)
    sales = category_sales(data, level="aisle")
    labels = dict(zip(data.aisles["aisle_id"], data.aisles["aisle"]))
    g = build_affinity_graph(assoc, sales, labels, min_lift=1.10, min_support=0.0)
    mapping = detect_communities(g)
    assert set(mapping.keys()) == set(g.nodes)
    # the two strong complements land in the same community
    assert mapping[1] == mapping[2]


def test_sample_data_recovers_planted_affinity():
    """If sample data exists, the strongest pairs should include known plants."""
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    if not os.path.exists(os.path.join(data_dir, "order_products.csv")):
        pytest.skip("sample data not generated")
    from affinity_network import load_data

    data = load_data(data_dir)
    baskets = build_category_baskets(data, level="aisle")
    assoc = pairwise_association(baskets)
    labels = dict(zip(data.aisles["aisle_id"], data.aisles["aisle"]))
    assoc["a_label"] = assoc["a"].map(labels)
    assoc["b_label"] = assoc["b"].map(labels)
    top_pairs = {
        frozenset([r.a_label, r.b_label]) for r in assoc.head(8).itertuples()
    }
    assert frozenset(["baby food formula", "diapers wipes"]) in top_pairs
    assert frozenset(["pasta", "pasta sauce"]) in top_pairs
