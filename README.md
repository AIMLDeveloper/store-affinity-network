# Store Category-Affinity Network

**Decision-support for retail store layout, built from customer baskets.**

This project turns transaction data into a *category-affinity network*: each
node is a product category, sized by its sales volume; each edge connects two
categories that customers tend to buy together, weighted by how strong that
association is. Community detection then groups categories into natural
"zones." A merchandiser reads the network to reason about adjacency and store
flow.

> **It is a decision-support tool, not an automated planogram generator.** The
> network surfaces structure — anchors, affinities, natural groupings — and a
> human makes the final layout call. That separation is deliberate: layout
> decisions depend on physical, operational and commercial constraints that
> don't live in the basket data, so the model informs the decision rather than
> making it.

![Category-affinity network](outputs/affinity_network.png)

In the example above (generated sample data), the strongest associations the
model recovers are intuitive and correct: *baby food ↔ diapers*,
*milk ↔ cereal*, *pasta ↔ pasta sauce*, *chips ↔ dips*. Each colour is a
community the algorithm found with no prior knowledge of the product taxonomy.

---

## Why this design

The brief is a classic retail-analytics problem I worked on in practice:
*given how customers actually shop, which categories belong near each other?*

The approach represents categories as a graph because layout is fundamentally
about **adjacency and grouping**, and a graph makes both first-class:

- **Node size = sales volume.** High-volume categories are the anchors a floor
  is built around (you place anchors first, then arrange complements near
  them).
- **Edge weight = association strength (lift).** Lift measures how much more
  often two categories co-occur than chance would predict — exactly the signal
  you want for "should these be adjacent?"
- **Communities = candidate zones.** Louvain community detection finds groups
  of categories that are densely associated with each other, which map
  naturally onto store zones.

### Association metric: lift

For two categories *A* and *B*:

```
lift(A, B) = P(A and B) / ( P(A) * P(B) )
```

- `lift > 1` → bought together **more** than chance (complementary → adjacency
  candidate)
- `lift = 1` → independent
- `lift < 1` → bought together **less** than chance

Only edges above a lift threshold are kept, so the graph shows genuine
complementary relationships rather than "both are simply popular." The export
also includes support (how common the pair is) and Jaccard similarity, so weak
but high-lift pairs can be filtered on confidence.

---

## What it produces

Running the analysis writes four artefacts to `outputs/`:

| File | What it is |
|------|------------|
| `affinity_network.png` | the annotated graph (above) |
| `associations.csv` | every co-occurring category pair with support, lift, Jaccard |
| `communities.csv` | suggested zones and their member categories + total sales |
| `layout_brief.md` | a human-readable merchandiser brief: anchors, adjacencies, zones |

The `layout_brief.md` is the deliverable a category manager would actually
read — it names the anchor categories to build around, the strongest adjacency
candidates, and the suggested zoning.

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. generate a small, realistic sample dataset (no download needed)
python src/generate_sample_data.py

# 2. run the analysis
python src/run_analysis.py

# coarser grouping by department instead of aisle:
python src/run_analysis.py --level department

# stricter association threshold (fewer, stronger edges):
python src/run_analysis.py --min-lift 1.25
```

Outputs land in `outputs/`.

### Tests

```bash
pytest -q
```

The tests validate the analytical core on a tiny hand-built market where the
correct answers are known, and confirm the sample generator's planted
affinities are recovered end-to-end.

---

## Using the real Instacart data

The sample data is structured to mirror the public **Instacart Online Grocery
Shopping Dataset** exactly, so you can swap in the real files without touching
any analysis code.

1. Download and unzip the dataset (Kaggle account required) into a folder, e.g.
   `instacart_raw/`.
2. Prepare it into this project's schema:

   ```bash
   python scripts/prepare_instacart.py --raw instacart_raw --out data --sample-orders 50000
   ```

   This passes the `products`/`aisles`/`departments` tables straight through and
   concatenates `order_products__prior.csv` + `__train.csv` into the single
   `order_products.csv` the project expects, subsampling orders so the run stays
   fast and the graph readable.
3. Run the analysis exactly as above.

---

## How the pieces fit

```
order_products + products
        │
        ▼
build_category_baskets        each order → set of categories
        │
        ▼
pairwise_association          support / lift / Jaccard per pair
        │
        ▼
build_affinity_graph          nodes sized by sales, edges = lift > threshold
        │
        ▼
detect_communities (Louvain)  natural zones
        │
        ├──► visualize           annotated network image
        └──► run_analysis        associations.csv, communities.csv, layout_brief.md
```

## Project layout

```
src/
  generate_sample_data.py   synthetic Instacart-structured data with planted affinities
  affinity_network.py       core engine: baskets, association metrics, graph, communities
  visualize.py              the annotated network plot
  run_analysis.py           CLI that runs the pipeline and writes all outputs
scripts/
  prepare_instacart.py      convert the real Kaggle dataset into the expected schema
tests/
  test_affinity_network.py  unit tests for the analytical core
```

## Notes and honest limitations

- **Sales is proxied** by line counts in the sample data. With real point-of-
  sale revenue, swap the `category_sales` measure for revenue — the rest is
  unchanged.
- **Lift is symmetric**; it tells you *that* two categories associate, not a
  direction. For directional rules (e.g. "buyers of A also buy B"), confidence
  in the associations table is the relevant column.
- **Layout is not optimised here by design.** Turning the network into a
  physical planogram is a separate, constraint-heavy problem (fixtures, cold
  chain, theft-sensitive items, regulatory adjacency rules) that belongs with a
  human and a space-planning tool.
