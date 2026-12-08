GitHub: <repository link>
Commit: <commit hash>

## 1
AUC counts how often a holder outranks a non-holder, so any strictly increasing transformation of the cosines leaves every comparison, and the AUC, unchanged. A non-rank statistic is the standardised gap between mean cosine of holders and non-holders (or the Brier score after calibrating cosine to a probability). It shows how far apart the groups are and whether a score can set a calling threshold. It can mislead when a few extreme cosines drive the mean, when scores are on different scales across stocks, or with very few holders.

## 2
I minimise the squared reconstruction error of the centred, recency-weighted holding matrix: min over U, V of || X - mean(X) - U V^T ||_F^2 at rank 16, solved exactly by truncated SVD. A missing holding is an observed 0, so "not reported" counts as a weak negative and cannot be told from "never considered". Sixteen dimensions lose niche stocks with few holders, position size (weights are binary), fine sector detail and individual investor quirks. Stocks without holdings use mu_IPO + 0.1 x ridge(text, SIC).

## 3
Yes. Cosine then ranks investors by how well each aligns with the single shared vector, so investors who buy many new issues rank first. My shared IPO vector scored Test 1 AUC 0.82 in a backtest. On Test 2 it scores 0.5: cos(i,A) = cos(i,B), so matched and crossed sums tie every time (I measured 0.500). A high Test 1 score may reflect investor appetite, not company-investor fit, so read it with Test 2.

## 4
First, targeting a follow-on offering or block trade: the space ranks investors who hold similar stocks, but I would want past placement results and actual allocation sizes. Second, spotting crowded holdings for risk monitoring: stocks with similar owner bases move together under forced selling; I would want position sizes, liquidity and evidence of past co-movement in returns before relying on it.

## 5
First, index and mandate holdings: a passive fund must hold a stock whatever its interest. Second, 13F reports are lagged snapshots without short positions, and a flipped IPO allocation can look like interest, or vanish before quarter-end. An extra test: use investors' indications of interest from the book-building order book, or check whether positions persist for two or more later quarters.

## 6
Partly. If every bank uses the same signal, the same investors are called by everyone, their attention and allocations become scarce, and the edge shifts to private data such as order-book history and relationships. Companies may broaden outreach to investors the tool ranks low; investors may hold more small positions to be seen. The model, trained on past holdings, can also entrench existing owners and lock out new ones.
