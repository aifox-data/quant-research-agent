# Evaluation methodology

Three independent layers, scored separately. Each catches failure modes the
others miss.

## 1. Retrieval-only metrics

**What it measures.** Whether the retriever surfaces the right *documents*,
ignoring everything the LLM does afterwards. If retrieval is broken, no
amount of clever prompting fixes it.

**Eval set.** `data/golden/retrieval_eval.jsonl` — one query per line with
the source IDs that should appear in the top-k:

```json
{"query": "betting against beta factor leverage constraints", "relevant_source_ids": ["arxiv:1305.4895"]}
```

**Metrics.**

- *Recall@k* — fraction of relevant documents recovered in top-k.
- *MRR* — reciprocal of the rank of the first relevant doc, averaged.
- *nDCG@k* — discounted cumulative gain, normalized so 1.0 = perfect ranking.

**Run.** `make eval-retrieval`.

**Why this layer first.** Cheap (no LLM), deterministic, and points the
finger directly at retrieval when the end-to-end answer is bad. Tune
chunk size, retriever weights, and reranker hyperparameters here.

## 2. RAGAS metrics

**What it measures.** Does the retrieved context support the answer?
Does the answer address the question? Did we retrieve enough?

**Metrics** (all in [0, 1]; higher better):

- *Faithfulness* — does every claim in the answer follow from the
  retrieved context? Catches hallucinations.
- *Answer relevancy* — is the answer actually about the question? Catches
  off-topic drift.
- *Context precision* — are top-ranked chunks actually relevant?
- *Context recall* — was everything needed for the answer retrieved?

**Mechanics.** RAGAS uses an LLM-as-judge under the hood. We use the
default LLM. The metrics correlate with human judgement well enough to
*monitor* changes, but not well enough to use as a single ranking
criterion in isolation.

**Eval set.** `data/golden/ragas_eval.jsonl`:

```json
{"question": "What is BAB?", "ground_truth": "Betting Against Beta — long low-beta, short high-beta, motivated by leverage constraints..."}
```

**Run.** `make eval-ragas`.

## 3. Domain golden set

**What it measures.** The thing the previous two layers don't catch:
*specific* factual claims and citation grounding for q-fin questions.

**Format.** `data/golden/qfin_questions.jsonl`:

```json
{
  "question": "...",
  "required_claims": ["BAB is long low-beta and short high-beta", ...],
  "required_citations": ["arxiv:1305.4895"],
  "forbidden_claims": ["BAB is a momentum factor", ...]
}
```

For each example, an LLM judge scores:

- did the answer make every required claim?
- did it cite every required source?
- did it avoid every forbidden claim?

Output is `score ∈ [0, 1]` per example, plus aggregate.

**Why this on top of RAGAS.** RAGAS is domain-agnostic. A q-fin answer
that confuses Carhart's momentum factor with BAB might score well on
RAGAS faithfulness (the claim is *internally* consistent with the
retrieved chunks) but fail the domain set (the claim is *wrong*). The
golden set is the only layer that catches that.

**Run.** `make eval-golden`.

## Putting it together

In CI we run only the retrieval-only metrics — they're fast, deterministic,
and don't burn API tokens. RAGAS and the golden set run on demand, locally
or in a manual workflow, when changes affect retrieval or prompts.

A regression caught only by the golden set is the highest-priority bug.
A regression caught only by retrieval metrics usually points at chunking
or retriever config and rarely needs a prompt change.
