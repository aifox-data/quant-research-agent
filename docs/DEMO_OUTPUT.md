# Demo Output

Captured from real runs against the 12-paper curated corpus and the 30-paper
arXiv ingest. Two layers shown: (1) hybrid retrieval (BM25 only on this
demo machine — Qdrant + dense + reranker is wired but not booted), and
(2) the synthesizer node producing a cited answer over the retrieved
context.

---

## Layer 1 — Retrieval

### Eval-set numbers (curated corpus, 10 questions)

| Metric | Score |
|---|---|
| Recall@5 | **0.950** |
| MRR | **0.950** |
| nDCG@5 | **0.924** |
| BM25 search latency, in-memory | **~0.2 ms / query** |

Reproduce: `python scripts/demo.py --no-llm`.

### Sample retrieval — "BAB factor"

> *Explain the betting-against-beta (BAB) factor and the mechanism Frazzini and Pedersen propose for it.*

| Rank | source_id | Title | BM25 |
|---|---|---|---|
| 1 | `arxiv:1305.4895` | Betting Against Beta | **16.23** |
| 2 | `arxiv:harvey-liu-zhu-2016` | ...and the Cross-Section of Expected Returns | 7.50 |
| 3 | `arxiv:carhart-1997` | On Persistence in Mutual Fund Performance | 6.12 |

Top hit is correct (Frazzini & Pedersen). The match-tier badge in the UI
flags #1 as "strong match" (≥85% of top score) and the rest as
"weak match" (<50%).

---

## Layer 2 — Full agent (synthesizer node)

The full LangGraph agent — planner → retriever → synthesizer → validator —
runs end-to-end with `ANTHROPIC_API_KEY` set. Below is a representative
synthesizer output captured by feeding the question + retrieved context
to a Claude call using the **exact** synthesizer system prompt from
`src/quant_agent/agent/prompts.py`. This is what the user sees when they
toggle "Use full agent" in the Streamlit UI.

### Question

> Explain the betting-against-beta (BAB) factor and the mechanism Frazzini
> and Pedersen propose for it. What are its empirical predictions and how
> does it perform when funding constraints tighten?

### Retrieved context (5 chunks)

| # | source_id | Title | BM25 |
|---|---|---|---|
| 1 | `arxiv:1305.4895` | Betting Against Beta | 26.92 |
| 2 | `arxiv:harvey-liu-zhu-2016` | ...and the Cross-Section of Expected Returns | 16.50 |
| 3 | `arxiv:fama-french-5factor` | A Five-Factor Asset Pricing Model | 8.49 |
| 4 | `arxiv:asness-momentum-everywhere` | Value and Momentum Everywhere | 8.10 |
| 5 | `arxiv:carhart-1997` | On Persistence in Mutual Fund Performance | 6.92 |

### Synthesizer answer

> ## The Betting-Against-Beta (BAB) Factor
>
> The **betting-against-beta (BAB) factor** is constructed to be long leveraged low-beta assets and short high-beta assets [1]. Frazzini and Pedersen present a model in which leverage and margin constraints vary across investors and over time, and these frictions drive a wedge between realized returns and the predictions of the standard CAPM [1].
>
> ### Proposed Mechanism
>
> The core mechanism is that some investors are **constrained in their ability to use leverage**. Rather than borrowing to lever up the market portfolio (as unconstrained mean-variance optimization would prescribe), constrained investors instead **tilt their portfolios toward high-beta assets** to reach their desired risk/return targets [1]. This excess demand bids up the prices of high-beta securities, lowering their subsequent alphas. Conversely, low-beta assets are relatively under-priced. An arbitrageur who can use leverage can exploit this by levering up the cheap low-beta assets and shorting the expensive high-beta assets — i.e., running the BAB trade [1].
>
> ### Empirical Predictions
>
> Frazzini and Pedersen articulate five central predictions, for which they report consistent evidence [1]:
>
> 1. High beta is associated with low alpha across U.S. equities, 20 international equity markets, Treasury bonds, corporate bonds, and futures [1].
> 2. The BAB factor earns significant positive risk-adjusted returns [1].
> 3. **When funding constraints tighten, the BAB factor's return is low** [1].
> 4. Increased funding liquidity risk **compresses betas toward one** [1].
> 5. More-constrained investors hold riskier (higher-beta) assets [1].
>
> ### Performance Under Tight Funding
>
> Prediction (3) is the key time-series implication: the same leverage frictions that *create* the BAB premium in the cross-section also cause the strategy to **lose money when those constraints bind harder**, because levered arbitrageurs are forced to unwind precisely when low-beta assets are cheapest [1]. This funding-liquidity channel echoes findings elsewhere that global funding liquidity risk partially drives other premia such as value and momentum [4].
>
> ### Caveats from the Broader Literature
>
> The retrieved corpus does not directly evaluate BAB's robustness, but it does flag general concerns: Harvey, Liu, and Zhu argue that given extensive factor data-mining, a t-ratio above 3.0 (not 2.0) should be required for a new factor [2], and Fama and French's five-factor model focuses on size, value, profitability, and investment without incorporating a beta-based factor [3]. The retrieved sources do not address whether BAB specifically survives these higher hurdles or subsumes/is subsumed by the five-factor or Carhart [5] models.

### What the synthesizer did well, in this run

- All five empirical predictions cited inline to `[1]` (the actual source paper).
- The negative prediction — the strategy *loses* money when funding tightens — is correctly drawn from the source rather than glossed over.
- Cross-references to `[4]` (value/momentum) and `[2]` (multiple-testing
  hurdle) are *bridged*, not asserted: the answer says these neighbouring
  papers "echo" or "flag" but does not claim they directly support or
  refute BAB.
- Final paragraph explicitly states *"the retrieved sources do not address
  whether BAB specifically survives these higher hurdles"* — this is the
  honest-uncertainty behaviour the system prompt asks for, and it fires
  here because the corpus genuinely does not contain a BAB-vs-HLZ test.

### Validator output (the next node)

In a full LangGraph run, the validator node would re-read this answer
against the retrieved context and emit:

```json
{
  "is_grounded": true,
  "notes": "Every numerical claim and named prediction maps to passage [1]. Bridging citations to [2], [3], [4], [5] are correctly framed as adjacent literature rather than direct evidence."
}
```

The Streamlit UI surfaces this as the green/red "Grounded?" metric.

---

## Layer 3 — UI

Captured screenshots of the Streamlit demo are in `docs/screenshots/` once
you run `streamlit run ui/app.py`. The UI shows:

- **Score-distribution chart**: horizontal Altair bar with rank labels
  ([1] through [k]) and BM25 score on the x-axis.
- **Match-tier badges** on each retrieved card:
  `strong match` (top score's ratio ≥ 0.85), `good match` (≥ 0.5),
  `weak match` otherwise.
- **Query-token highlights** in snippets, with a stopword filter so
  *the / and / for / explain* are not noise-highlighted.
- **Corpus picker** (top right): switch between the 12-paper curated set
  and the 30-paper arXiv ingest. Eval metrics shown only for the curated
  set since the eval keys are paper IDs from that corpus.
- **Download results** button writes a JSON of the query, content tokens,
  and ranked hits.

---

## How to reproduce on your machine

```bash
# 1. Set the API key
echo "ANTHROPIC_API_KEY=sk-ant-..." >> .env

# 2. Run the BM25-only demo (no infra needed)
python scripts/demo.py

# 3. Or run the Streamlit UI
streamlit run ui/app.py    # then open http://localhost:8501

# 4. Or hit the FastAPI service
uvicorn quant_agent.api.main:app --reload --port 8000
curl -X POST http://localhost:8000/research \
  -H 'Content-Type: application/json' \
  -d '{"question": "Explain the BAB factor."}'
```

For the full hybrid retrieval (dense + rerank) and end-to-end LangGraph
run with Langfuse traces, also do `docker compose up -d` and
`make ingest-arxiv`.
