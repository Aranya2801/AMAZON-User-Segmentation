# Customer segmentation on the Amazon customer dataset

Aranya Ghosh · v2, November 2026

All numbers here come from `python -m amzseg.pipeline` with `seed: 42`, so you can regenerate them. Tables are in `reports/tables/` and figures in `reports/figures/`.

## 1. Question

The dataset has 5,000 customers and 29 columns, and it ships with a `customer_segment_label` that has 5 classes. I wanted to answer three questions:

1. Do natural groups exist in the customers' behaviour without using the label, and how many?
2. Are those groups stable, or are they an artefact of the algorithm and the random seed?
3. How do they relate to the provided labels? What does the label actually encode?

The first version of this repo reported a 0.83 silhouette and 98.8% F1. Neither came from code in the repo, and as shown below neither holds up. This version starts again from the data.

## 2. Data audit

| check | rows |
|---|---|
| `num_returns > total_orders` (return rate up to 300%) | 211 |
| `total_orders == 0` but `total_spend_usd > 0` | 227 |
| missing values / duplicate IDs | 0 / 0 |
| `avg_order_value` ≠ spend / orders | 0 |

I dropped the 211 rows with more returns than orders. There is no sensible repair for them. For the 227 zero-order rows with spend, I set the order count to 1, because one uncounted order is the most plausible explanation. That leaves **4,789 customers**.

### Which columns carry information?

For each column I measured how much it differs across the provided segments: a Kruskal–Wallis ε² for numeric columns and Cramér's V for categorical ones, with Bonferroni-corrected p-values (`signal_audit.csv`, fig. 1).

![signal audit](figures/01_signal_audit.png)

Only 10 of the 27 columns differ across segments. These are spend, CLV, browsing time, orders, wishlist size, review score, AOV, returns, return rate and satisfaction rating. The other 17 are flat: demographics, region, device, payment, category, Prime status, tier, discount and coupon use, and **`last_purchase_days_ago` and `churn_risk_score`**.

That last point matters. Recency is the R in RFM, and it is uniform (0–729 days) and identical across segments. `churn_risk_score` has no correlation with recency (r = −0.009) or with any other column. It is noise. Any "churn" conclusion drawn from this dataset, including the ones in v1, is unsupported.

![recency and churn](figures/07_recency_churn_flat.png)

The RFM scores are still computed and saved in the processed file, but they are not used for clustering. On this data only F and M mean anything.

## 3. Method

**Features (7):** log spend, log orders, log AOV, return rate, average review score, log wishlist size, and daily browsing minutes. The spend, order, AOV and wishlist columns are right-skewed (spend has a skew of about 1.7). Without the logs, k-means mostly just slices along spend. Everything is standardised.

**Algorithms:** k-means (10 inits), a full-covariance Gaussian mixture (3 inits), and Ward agglomerative clustering, each run for k = 2…10.

**Choosing k:**
- Three internal indices: silhouette, Davies–Bouldin and Calinski–Harabasz. I used the rank-average of the three rather than trusting any single one.
- Bootstrap stability: refit on 80% subsamples and compare to the full-data solution with ARI (20 rounds per k, then 50 rounds for the chosen k). Values of k with a mean ARI below 0.95 are excluded.
- A business constraint of k ≥ 4. All three indices prefer k = 2 or 3, which splits customers into active and inactive. That split is real but not useful for targeting. I state the constraint openly rather than hiding it inside the index choice.

**Null baseline:** I shuffled every column independently, which keeps the marginal distributions but destroys the joint structure, then re-clustered 20 times. If the real silhouette doesn't clearly beat this, the "segments" are just a property of the marginals.

**External check (after clustering):** ARI and NMI between the clusters and the provided labels. The labels play no part in fitting or in choosing k.

## 4. Results

### Model selection

![k selection](figures/02_k_selection.png)

| algorithm | k | silhouette | Davies–Bouldin | Calinski–H. | stability ARI | ARI vs label |
|---|---|---|---|---|---|---|
| **k-means** | **5** | **0.369** | **1.065** | **2936** | **0.991 ± 0.008** | 0.696 |
| Ward | 5 | 0.366 | 1.083 | 2850 | 0.961 ± 0.003 | 0.709 |
| GMM | 4 | 0.308 | 1.072 | 2781 | 0.813 ± 0.191 | 0.688 |

k-means and Ward agree closely. The GMM is unstable: across bootstraps it flips between two different solutions (fig. 3, left), so I discarded it.

![stability](figures/03_stability_null.png)

The real silhouette of 0.369 is about three times the null baseline (mean 0.121, max 0.125 over 20 shuffles), so the structure is real. It is also nowhere near the 0.83 that v1 claimed. A silhouette of 0.37 means the groups overlap noticeably at the edges, which is typical for customer data.

### The five segments

![pca](figures/04_pca_clusters.png)
![profiles](figures/05_cluster_profiles.png)

| segment | customers | share of revenue | median orders | median spend | what stands out |
|---|---|---|---|---|---|
| High Value | 2,001 (41.8%) | **93.8%** | 38 | $4,534 | high AOV, few returns, reviews ≈ 4.2 |
| Browser / Deal Seeker | 955 (19.9%) | 3.5% | 18 | $471 | 160 min/day browsing, 57 wishlist items, ~32% returns |
| Occasional Buyer | 773 (16.1%) | 2.0% | 8 | $338 | middle of the road |
| Low Engagement | 860 (18.0%) | 0.4% | 3 | $55 | 10 min/day, reviews ≈ 2.1 |
| One-off Buyer | 200 (4.2%) | 0.3% | 1 | $95 | bought once **and returned it** (median return rate 100%) |

"Low Engagement" is deliberately not called "inactive" or "churned". Recency carries no information here, so I can't say these customers have left.

![revenue share](figures/09_revenue_share.png)

### Clusters vs. the provided labels

![contingency](figures/06_cluster_vs_label.png)

There are two disagreements, and both are informative:

- **Loyal Shopper + Premium Spender merge into High Value.** In the 7 behavioural features these two labels sit next to each other (fig. 4, right-hand blob). With k = 6, k-means does separate them, with Premium having higher AOV and Loyal more orders. Agreement with the labels then rises to ARI 0.856 / NMI 0.856, but the silhouette drops to 0.320 and the rank-average prefers k = 5. So the split exists but is weak. For targeting I'd treat it as a second-level split inside High Value.
- **One-off Buyers are split by the labels.** The provided labels put 104 of these customers in Inactive and 93 in Occasional. The depth-3 tree below shows the label cuts them at about $100 of spend. Behaviourally, though, the group is coherent and has its own story: one order, which was then returned. For the business it's arguably the most actionable group, because something went wrong with that first purchase.

### What does the label encode?

| model (5-fold CV, numeric columns) | macro F1 |
|---|---|
| random forest | 0.991 ± 0.003 |
| hist gradient boosting | 0.990 ± 0.004 |
| logistic regression | 0.980 ± 0.003 |
| **decision tree, depth 3** | **0.963 ± 0.004** |
| majority class | 0.070 |

A three-level tree gets within three points of the random forest. Its rules (`shallow_tree_rules.txt`):

```
spend ≤ 800 → wishlist ≤ 19.5 → spend ≤ 100 → Inactive, else Occasional
            → wishlist > 19.5 → Bargain Hunter
spend > 800 → spend > 5005 or returns > 2 → Premium, else Loyal
```

So the label is close to a hand-written rule on spend, wishlist size and returns, and the near-perfect F1 is expected rather than impressive. The ablation (fig. 8) supports this:

- Dropping the spend columns costs only 0.022 F1, because orders and browsing time stand in for them.
- Training on the 10 flat columns alone gives an F1 of 0.200, which is chance level for 5 balanced classes.
- `satisfaction_rating` on its own reaches an F1 of 0.318. It is partly a label leak: "Very Dissatisfied" appears only in Inactive, and "Very Satisfied" appears only in Loyal and Premium.

![ablation](figures/08_ablation.png)

Permutation importance on a held-out split ranks browsing time (0.28), spend (0.24), orders (0.17) and wishlist (0.14) at the top, with everything else under 0.01.

## 5. Corrections to v1

| v1 claim | what the data says |
|---|---|
| silhouette 0.8328 | 0.369 for the best solution, and no setting I tried came close to 0.8 |
| 98.8% F1 as a modelling result | reproducible (0.991), but a depth-3 tree gets 0.963; it reflects how the label was made |
| Inactive users have churn risk > 0.72 | median churn score is 0.50 in every segment |
| Premium Spenders drive ~48% of revenue | 70.3% (labelled Premium); High Value cluster 93.8% |
| Prime ⇒ 2.3× LTV | mean CLV is $3,186 for Prime vs $3,214 for non-Prime |
| mobile is dominant (~42%) | the five devices are each 19–20% |
| GMM silhouette 0.17 vs k-means 0.83 | 0.31 vs 0.37 at their chosen k |

## 6. Limitations

- The dataset is almost certainly synthetic. Columns are independently uniform, the segments were generated from a few columns, and the noise columns are pure noise. These findings describe this dataset, not real Amazon customers. The method is the part that transfers.
- Because recency is uninformative, there's no time dimension, so I can't make churn or lifecycle claims.
- The `k ≥ 4` constraint and the 0.95 stability threshold are judgement calls. Both are set in `configs/config.yaml`, and changing them changes the answer: without them, k = 2 or 3 wins.
- The cluster names are assigned by simple rules that I wrote after looking at the profiles.
- `data/legacy/mall_customers_200.xlsx` (200 customers with age, income and rating) was in the original upload. It's a different dataset and isn't used here.

## 7. Reproducing

```bash
pip install -r requirements.txt && pip install -e .
python -m amzseg.pipeline        # ~2-3 min on a laptop
pytest -q
```

## References

- Hennig, C. (2007). Cluster-wise assessment of cluster stability. *Computational Statistics & Data Analysis*, 52(1).
- Lange, T., Roth, V., Braun, M., Buhmann, J. (2004). Stability-based validation of clustering solutions. *Neural Computation*, 16(6).
- Rousseeuw, P. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. *J. Comput. Appl. Math.*, 20.
- Hughes, A. M. (1994). *Strategic Database Marketing*. (RFM)
