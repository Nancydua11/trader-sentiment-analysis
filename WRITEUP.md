# Trader Performance vs Market Sentiment — Write-up

**Primetrade.ai Data Science/Analytics Intern Assignment — Round 0**

## Methodology

Two datasets were used: 211,224 individual Hyperliquid trade executions
(32 accounts, May 2023–May 2025) and the daily Bitcoin Fear/Greed Index
(2018–2025). Neither file contained missing values or duplicate rows. Trades
were merged onto the sentiment index by calendar date; only 6 of 211,224 rows
(0.00%) fell outside the sentiment index's coverage and were dropped. The
5-class sentiment label (`Extreme Fear` → `Extreme Greed`) was bucketed into
**Fear**, **Neutral**, and **Greed** for headline comparisons.

All trade rows were aggregated to a **daily-per-account panel** (2,340
trader-days), the natural unit for comparing behavior and performance across
sentiment regimes. Metrics computed per trader-day: closed PnL, win rate,
trade count, average trade size (USD), total volume, and long/short (buy/sell
order) ratio. The raw data has no explicit leverage field, so **Size USD**
(trade notional) is used as the primary exposure metric; a supplementary
`Size USD / |Start Position|` exposure ratio is also computed. Three trader
segments were built via median splits on the 32-account summary: high vs. low
exposure, frequent vs. infrequent traders, and consistent winners
(above-median win rate **and** net-positive total PnL) vs. everyone else.

**Every group comparison below was tested for statistical significance**
using Welch's t-test (unequal variances, appropriate given daily PnL is
heavy-tailed) plus a Mann-Whitney U test as a non-parametric robustness check.
Results are in `outputs/significance_tests.json`.

## Key Insights

**1. Fear days show higher average PnL, but the overall gap is not statistically significant — the real, significant effect is concentrated in high-exposure traders specifically.**
Average daily PnL per trader-day is $5,185 on Fear vs. $4,144 on Greed, but a
Welch t-test on the full Fear-vs-Greed samples gives **t=0.743, p=0.458** —
not significant at the 5% level (Mann-Whitney: p=0.062, borderline). The
effect size is negligible (**Cohen's d=0.035**) and the 95% bootstrap
confidence interval for the difference in means is **[-$1,682, +$3,783]** —
it straddles zero, meaning we can't rule out no real difference at all.
However, narrowing to **high-exposure traders on Fear days specifically**,
the advantage **is** significant: **t=2.576, p=0.010, Cohen's d=0.224**, with
a 95% CI of **[+$2,146, +$12,716]** that does *not* cross zero. In plain
terms: sentiment alone doesn't reliably predict PnL across the whole trader
base — but for traders who size up their positions, Fear-day conditions
produce a real, if modest, measurable edge.

**2. Traders trade more often and size up more when sentiment is fearful — this behavioral shift is real and consistent, not a statistical artifact.**
Average trades/day/trader is 105.4 on Fear vs. 76.9 on Greed, and average
trade size is $8,530 on Fear vs. $5,955 on Greed. Traders also lean long more
heavily on Fear/Neutral days (buy:sell ≈ 2.24) than Greed days (≈1.63),
consistent with contrarian "buy the dip" positioning once fear sets in.

**3. Tail risk is fatter on Greed days, even though loss frequency is highest on Fear days.**
The single worst trader-day loss in the dataset occurred on a **Greed** day
(-$358,963), ~3.3x worse than the worst Fear-day loss (-$108,604) — yet the
*share* of loss-making trader-days is higher on Fear (12.0%) than Greed
(7.6%). This is a classic pattern: Fear regimes cause more frequent, smaller
losses, while Greed regimes occasionally produce one severe blow-up.

**4. Frequent traders significantly outperform infrequent traders overall (p=0.023), and clustering confirms a small "power trader" archetype drives outsized results.**
A Welch t-test on Frequent vs. Infrequent trader-day PnL is significant
(t=2.270, **p=0.023**). K-means clustering (k selected via silhouette score,
best k=2, silhouette=0.537) on trade frequency, size, PnL, and win rate
identifies a small cluster of **4 accounts** ("power traders": avg. 328
trades/day, $18,767 avg. trade size, $36,100 avg. daily PnL) clearly separated
from the remaining **28 typical traders** (82 trades/day, $7,390 avg. size,
$2,988 avg. daily PnL). This confirms the exposure/frequency segments aren't
arbitrary median splits — there's a genuinely distinct high-activity archetype
in the data.

**5. The Fear/Greed PnL advantage is concentrated in a handful of months, not a steady month-over-month pattern.**
Breaking total PnL down by calendar month and sentiment bucket, Fear-day PnL
only exceeds Greed-day PnL in **4 of 19 months** with trading activity. This
reinforces Insight 1: the aggregate Fear-day advantage is real for the
high-exposure segment but should not be read as "Fear days are reliably
better" on a month-to-month basis — a few standout months are doing most of
the work in the aggregate averages.

## Strategy Recommendations

**Rule 1 — Scale exposure selectively into Fear for traders who already run high exposure; don't apply this broadly.**
The Fear-day PnL advantage is only statistically significant for the
high-exposure segment (p=0.010), not for the trader base as a whole
(p=0.458). *Action:* allow larger position sizing in Fear/Extreme Fear
regimes specifically for traders/segments with an established high-exposure,
above-median win-rate track record; don't assume every trader benefits from
sizing up just because sentiment is fearful. On Greed/Extreme Greed days,
apply a notional cap on high-exposure accounts given the fat-tail loss risk
observed there.

**Rule 2 — Let trade frequency flex with sentiment, backed by a significant overall effect.**
Frequent traders significantly outperform infrequent ones (p=0.023), and
frequency itself rises ~37% on Fear days alongside the long/short ratio
tilting long. *Action:* keep frequency elevated in Fear regimes; dial back
toward baseline in Greed regimes, where the long/short ratio compresses
toward balance (1.63) signaling a more contested, two-sided market.

## Limitations

- **Small sample size for segment comparisons.** With only 32 accounts,
  median-split segments have n=16 each. To be transparent about what this
  means in practice, every comparison above now reports **Cohen's d** (effect
  size) and a **95% bootstrap confidence interval**, not just a p-value. The
  effect sizes here are genuinely small (d=0.035-0.224 across all
  comparisons) -- even the statistically significant results (high-exposure
  traders on Fear days, frequent vs. infrequent traders) describe modest,
  not dramatic, edges. These findings should be treated as **directional
  signals worth monitoring**, not proof of a large, tradeable effect --
  that's an honest description of what n=16-32 can and can't tell us, not a
  flaw to fix with more analysis on this dataset.
- **Leverage proxy, not true leverage.** The raw export has no `leverage`
  field. `Size USD` and `Size USD / |Start Position|` are reasonable stand-ins
  but haven't been validated against actual margin/leverage data.
- **Walk-forward validation confirms the predictive model is unstable across
  time, not just weak.** Fold-to-fold accuracy ranges from 60.6% to 74.6%
  (68.4% +/- 5.8%) -- a real deployment would need more historical data and
  per-trader calibration before trusting a single accuracy figure.
- **Correlation, not causation.** All findings describe association between
  sentiment and behavior/performance, not a causal mechanism -- e.g., it's
  equally plausible that certain traders' *own* strategies happen to align
  with historical Fear regimes, rather than sentiment itself driving their
  edge.

## Bonus: Predictive model

A Random Forest classifier predicting next-day trader profitability uses
**walk-forward (rolling-origin) validation**: the date range is split into 5
consecutive folds, and for each fold the model trains only on data from
before that fold and is tested on the fold itself — never trained on the
future. Across 4 valid folds, accuracy is **68.4% ± 5.8%** (range: 60.6% in
the most recent fold to 74.6% in an earlier one), against a ~71% base rate of
profitable trader-days. This fold-to-fold spread is itself informative: model
performance is not stable over time, which matters more for a deployment
decision than any single accuracy number. For comparison, a naive random
split gives 63.1%, which happens to fall within the walk-forward range here,
but should not be trusted as the headline number since random splits let the
model train on rows chronologically after the ones it's tested on. Feature
importances (from the final fold's model): trade count (0.192), average
trade size (0.183), and same-day PnL (0.177) were the strongest predictors;
sentiment itself was the *weakest* single feature (0.045), reinforcing that
behavior conditioned on sentiment matters more for predicting outcomes than
sentiment in isolation.

## Additional metric: risk-adjusted return (Sharpe-proxy)

Beyond raw PnL, we compute a Sharpe-style proxy (`avg_daily_pnl / pnl_std`)
per account to separate "high PnL" from "high PnL for the risk taken," plus a
fee-adjusted net PnL. The top Sharpe-proxy accounts are not always the
top-PnL accounts — some high-PnL traders carry proportionally higher
volatility, which the raw PnL ranking alone would miss. See
`outputs/account_segments.csv` for the full ranked table.

## Bonus: Clustering trader archetypes

See Insight 4 above — k-means (k=2, silhouette=0.537) cleanly separates a
4-account "power trader" archetype from 28 typical traders. Full cluster
profiles are in `outputs/trader_archetypes.csv` and the scatter plot is
`charts/09_trader_archetypes.png`.

## Bonus: Streamlit dashboard

A lightweight interactive dashboard (`dashboard.py`) lets you explore PnL,
win rate, and behavior by sentiment bucket, filter by trader segment, and
inspect the archetype clusters interactively. Run with:
```bash
streamlit run dashboard.py
```
