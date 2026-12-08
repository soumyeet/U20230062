# Design

## Data and cutoffs
All holdings in `holdings.csv` were filed on or before 27 Feb 2026, so the 2 March 2026 cutoff is applied as `filing_date <= 2026-03-02` (all four 2025 quarter-ends). External text is dated before the relevant event: for each 2026 listing and each 2025-H2 listing I use the latest S-1/F-1 (or amendment) filed strictly before the listing date; for established stocks, the latest 10-K/20-F filed by 2 March 2026. SIC codes come from the SEC submissions record. Nothing published after these dates is used. Language models: only `bge-base-en-v1.5` at the pinned revision, run locally, never asked about a named company. `external.parquet` stores SIC, filing dates and the 768-d text embeddings, so `make_vectors.py` runs offline.

## Investors and stocks that have holdings (133 stocks)
I build a 200 x 197 matrix: 1 if the investor reported the stock, weighted by recency (newest quarter 1, each earlier quarter halved). Binary weights beat log-dollar weights in my backtests, and the weighting stops very large positions dominating. Each stock column is centred (removing the popularity direction) and I take a rank-16 truncated SVD. Investors get U*sqrt(S), stocks V*sqrt(S), so both live in one space and cosine is the only score. The 2025-H2 IPO columns are included on purpose: this makes the investor vectors encode who buys new listings. Missing holdings are treated as zeros, an implicit weak negative.

## Listings without holdings (64 stocks: all 44 2026 IPOs, 20 never-held 2025 IPOs)
A first backtest, hiding the 2025-H2 IPOs and using only established-stock holdings, gave text-built vectors a Test 1 AUC of about 0.52, near chance. Holdings alone showed why: ranking investors by the number of other IPOs they hold gives AUC 0.91 (22 testable IPOs), and the best possible 16-d vector for each stock reaches 0.95. Investors who buy new issues buy many of them. So each new stock gets

v = mu_IPO + 0.1 * dev(text)

where mu_IPO is the mean SVD vector of the 33 IPO stocks that have holdings, and dev is a ridge regression from [text embedding, 2-digit SIC (weight 0.3)] to the deviation of a stock's vector from its group mean (established or IPO), trained on all 133 stocks with holdings. Text is chunked (about 180 words), embedded and averaged; stocks without text get the average feature. The ridge penalty is chosen by leave-one-out. The shared term supplies the "who buys IPOs" signal, and the text term supplies differences between listings.

## How I reached 16 dimensions and beta = 0.1
Dimensions: a backtest fitted on filings public by 31 Aug 2025 and predicting December 2025 holdings, scored like Test 3 (149 investors), gave AUC about 0.60-0.61 at k=8, 0.60-0.63 at k=16 and 0.57-0.59 at k=32 across four weighting and centring variants; k=16 was the highest in every variant. It is also the required size, so I did not search further.

Beta: temporal backtest of Tests 1 and 2 (fit to 30 Nov 2025; test the six Q4-2025 IPOs with at least 3 holders, 15 listing pairs):

| beta | Test 1 AUC | Test 2 |
|---|---|---|
| 0 (one vector for all new stocks) | 0.824 | 0.500 |
| 0.1 | 0.833 | 0.741 |
| 0.3 | 0.757 | 0.756 |
| 0.5 | 0.720 | 0.744 |

beta = 0 gives exactly 0.5 on Test 2, because identical stock vectors make the matched and crossed sums equal. Text lifts Test 2 to about 0.74 and stays flat after beta 0.2, while Test 1 falls, so I chose the small beta that keeps nearly all of the Test 1 score. SIC alone added nothing on Test 2; the text embedding carried the gain.

Test 3 check: adding IPO columns to the SVD left Test 3 unchanged on established stocks (0.613 vs 0.613 when fitted to November 2025).

## Limitations
- Only six listings were testable in the temporal backtest, so differences below about 0.05 are noise; I therefore preferred a small, simple beta.
- Established stocks' 10-K text may postdate the simulated dates in my backtests; business descriptions change slowly, so I treat this as a small leak.
- SIC codes are the current SEC record, not as of the listing date.
- Investor vectors reflect 2025 behaviour; whether the IPO-buyer pattern persists into March-June 2026 is assumed, not tested.
- Test 3 AUC is modest (about 0.6): sixteen dimensions fitted to 100 widely held stocks capture broad style, not individual taste.
