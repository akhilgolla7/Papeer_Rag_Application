# Papeer-RAG Evaluation Report

Automated regression evaluation of the papeer-rag pipeline using DeepEval.
Goldens were synthesized from `documents/Openclaw_Research_Report.pdf` and
each question was run through the full LangGraph RAG pipeline (routing,
retrieval, generation).

---

## Run Summary

| Field                | Value             |
| -------------------- | ----------------- |
| Total test cases     | 10                |
| Passed               | 5                 |
| Failed               | 5                 |
| Overall pass rate    | **50.00%**        |
| Wall-clock time      | 53.45 s           |
| Token cost (OpenAI)  | $0.3627           |
| Judge model          | gpt-5.4-mini      |
| Metric threshold     | 0.70              |

---

## Aggregate Metrics

| Metric                | Average Score | Pass Rate    | Total | Status |
| --------------------- | ------------: | -----------: | ----: | :----: |
| Contextual Precision  |          0.97 |     100.00%  |    10 |   ✅   |
| Contextual Recall     |          0.98 |     100.00%  |    10 |   ✅   |
| Contextual Relevancy  |          0.71 |      50.00%  |    10 |   ⚠️   |
| Answer Relevancy      |          0.96 |     100.00%  |    10 |   ✅   |
| Faithfulness          |          0.99 |     100.00%  |    10 |   ✅   |

---

## Interpretation

| Metric                | What it measures                                                   | Verdict                                                                                    |
| --------------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------ |
| Contextual Precision  | Fraction of retrieved chunks that are relevant to the question.    | Strong — the retriever rarely surfaces off-topic chunks.                                    |
| Contextual Recall     | Whether retrieval covers the info needed to reach the ground truth.| Strong — the answer's supporting evidence is consistently present in retrieved context.     |
| Contextual Relevancy  | Sentence-level relevance of the retrieved context to the question. | **Weak** — retrieved chunks are on-topic but carry noise (unrelated sentences).             |
| Answer Relevancy      | How well the generated answer addresses the question.              | Strong — the generator stays on task.                                                       |
| Faithfulness          | Whether the answer is grounded in the retrieved context.           | Strong — near-zero hallucination.                                                           |

The pipeline is retrieving the *right documents* (precision ≥ 0.97,
recall ≥ 0.98) and the generator is doing its job (relevancy 0.96,
faithfulness 0.99). The single weak spot is **sentence-level density** of
the retrieved context — chunks are correct but too broad.

---

## Root Cause: Contextual Relevancy

`ContextualRelevancyMetric = relevant_sentences / total_sentences` in
the retrieved context. A 0.71 average means ~29% of what the retriever
returns is filler — technically from a relevant chunk, but not answering
the question. Contributing factors in the current setup:

| Cause                                                     | Location                        |
| --------------------------------------------------------- | ------------------------------- |
| Chunk size is large (1000 chars, 200 overlap)             | `backend/paper_loader.py:13-14` |
| `k` is agent-chosen and can go up to 4+ chunks            | `backend/rag_graph.py` retriever tool |
| Similarity search returns near-duplicates (high overlap)  | `backend/vector_store.py:129`   |
| Eval query has a boilerplate suffix diluting the vector   | `evaluate.py:105`               |

---

## Recommendations (Ordered by Impact)

| # | Change                                                       | Expected Impact | Effort |
| - | ------------------------------------------------------------ | :-------------: | :----: |
| 1 | Reduce `CHUNK_SIZE` → 500, `CHUNK_OVERLAP` → 100             |      High       |  Low   |
| 2 | Cap retrieval to `k=3` (or lower)                            |     Medium      |  Low   |
| 3 | Switch similarity search to MMR (diversify results)          |     Medium      |  Low   |
| 4 | Add a reranker (LLM filter or Cohere Rerank) post-retrieval  |      High       | Medium |
| 5 | Drop the " as per the report..." suffix in `evaluate.py`     |      Low        |  Low   |
| 6 | Upgrade to `text-embedding-3-large` (requires re-embedding)  |     Medium      | Medium |
| 7 | Structure-aware chunking (headings/sections)                 |      High       | Medium |

Recommended first pass: **changes 1 + 2 + 3** — cheap, no schema changes,
and each targets the sentence-density problem directly. Re-run
`evaluate.py` after regenerating `goldens.json`.

---

## Notes

- Contextual Precision/Recall/Relevancy grade the **retriever**;
  Answer Relevancy and Faithfulness grade the **generator**. Split
  scoring lets us localize regressions to one side of the pipeline.
- Threshold is 0.70 uniformly. Contextual Relevancy at 0.71 average is
  right at the line, but individual cases dip below — hence the 50% pass
  rate on that metric alone.
- Rerun via `uv run python evaluate.py`; delete `goldens.json` to force
  regeneration of the test set.
