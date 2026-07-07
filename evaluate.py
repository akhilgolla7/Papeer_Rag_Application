"""
End-to-end evaluation harness for the papeer-rag pipeline.

Generates (or reloads) a synthetic golden dataset from a source PDF using
DeepEval's Synthesizer, runs each golden's question through the actual
LangGraph RAG pipeline, and scores the answers with five DeepEval metrics
(contextual precision/recall/relevancy, answer relevancy, faithfulness).

Why this file exists:
    Regression testing a RAG system is hard because both the retriever and
    the generator can silently drift. Running the same goldens after each
    change gives us numeric floors to watch — a metric dropping below the
    threshold flags a regression before it reaches production.
"""

import json
from pathlib import Path
from typing import cast
from uuid import uuid4

# sys.stdout.reconfigure()

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric
)
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import ContextConstructionConfig
from deepeval.test_case import LLMTestCase

from backend.paper_loader import load_document
from backend.rag_graph import build_graph
from backend.vector_store import add_paper

load_dotenv()

# ── Evaluation config ────────────────────────────────────────────────────────
# Source PDF that seeds the synthetic goldens, cache location for goldens
# JSON, and the knobs that control synthesis breadth (MAX_CONTEXTS) and depth
# (GOLDENS_PER_CONTEXT). METRIC_THRESHOLD is the pass/fail line for every
# DeepEval metric; anything below it is considered a regression.
PDF_PATH = "documents/Openclaw_Research_Report.pdf"
GOLDENS_FILE = Path("goldens.json")
MAX_CONTEXTS = 5
GOLDENS_PER_CONTEXT = 2
METRIC_THRESHOLD = 0.7


def generate_goldens() -> list:
    """
    Synthesize an evaluation dataset from PDF_PATH and cache it as JSON.

    DeepEval's Synthesizer chunks the PDF into contexts, then asks an LLM
    to write question/expected-answer pairs grounded in each context. We
    keep only pairs where both `input` and `expected_output` are non-empty
    because the metrics can't score a pair with a missing answer.

    Why cache to disk:
        Synthesis is expensive (many LLM calls) and non-deterministic.
        Pinning the goldens to `goldens.json` lets us compare eval runs
        across code changes without the dataset also shifting under us.
        Delete the file to force regeneration.
    """
    # if GOLDENS.exists():
    #     return [Golden(**g) for g in json.loads(GOLDENS.read_text())]

    synthesizer = Synthesizer()
    goldens = synthesizer.generate_goldens_from_docs(
        document_paths=[PDF_PATH],
        include_expected_output=True,
        max_goldens_per_context=GOLDENS_PER_CONTEXT,
        context_construction_config=ContextConstructionConfig(
            max_contexts_per_document=MAX_CONTEXTS,
        ),
    )
    pairs = [
        {"input": g.input, "expected_output": g.expected_output}
        for g in goldens
        if g.input and g.expected_output
    ]
    GOLDENS_FILE.write_text(
        json.dumps(pairs, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return pairs


def load_goldens() -> list[dict]:
    """
    Load the cached goldens from GOLDENS_FILE as a list of {input, expected_output} dicts.

    This mirrors the shape written by `generate_goldens`, so `main` can
    treat "cached" and "freshly generated" the same way. `encoding="utf-8"`
    is explicit so accented characters in questions don't break on Windows.
    """
    return json.loads(GOLDENS_FILE.read_text(encoding="utf-8"))


def run_rag_query(graph, query: str, session_id: str) -> tuple[str, list[str]]:
    """
    Invoke the compiled RAG graph with a single query and return (answer, retrieved_context).

    The returned `retrieval_context` is the flat list of chunk texts the
    graph pulled from Qdrant. DeepEval's contextual metrics need this to
    score whether the retriever surfaced the right passages *before*
    judging the generator's output.

    Why a fresh thread_id per call:
        The SqliteSaver checkpointer keys state on `thread_id`; reusing an
        ID would leak conversation history across independent goldens and
        pollute the state each pair sees on entry.
    """
    config = {"configurable": {"thread_id": str(session_id)}}
    final_state = graph.invoke(
        {
            "messages": [HumanMessage(content=query)],
            "session_id": session_id,
            "query": query,
            "retrieved_docs": [],
            "retrieval_attempts": 0,
            "rewrite_count": 0,
        },
        config=config,
    )
    answer = final_state.get("answer") or ""
    retrieval_context = [doc.page_content for doc in (final_state.get("retrieved_docs") or [])]
    return answer, retrieval_context


def main() -> None:
    """
    Orchestrate a full evaluation run: load/generate goldens, run RAG, score, persist.

    The flow is: prepare goldens → build a fresh graph on an eval-only
    checkpoint DB → for each golden, spin up an isolated session, run the
    query, collect the answer + retrieved context into an LLMTestCase →
    run all five DeepEval metrics in parallel → serialize a summary JSON
    of per-case scores and pass/fail verdicts.
    """
    # ── Prepare goldens ─────────────────────────────────────────────────
    # Prefer the cached dataset so eval runs are comparable across code
    # changes; fall back to generating when the cache doesn't exist yet.
    pairs = load_goldens() if GOLDENS_FILE.exists() else generate_goldens()

    # ── Load the source document and build the graph ────────────────────
    # `docs` is loaded once and reused across pairs because it's the same
    # PDF for the whole run — chunking is expensive to redo. The graph is
    # given a dedicated checkpoint DB so eval state doesn't mix with the
    # app's production `checkpoints.db`.
    docs = load_document(PDF_PATH)
    graph = build_graph(db_path="eval_checkpoints.db")

    # ── DeepEval metrics ────────────────────────────────────────────────
    # Contextual{Precision,Recall,Relevancy} judge the retriever;
    # AnswerRelevancy and Faithfulness judge the generator. Bundling all
    # five gives a full picture — a bad answer could stem from either
    # side, and the split lets us diagnose which one regressed.
    metrics = [
        ContextualPrecisionMetric(threshold=METRIC_THRESHOLD, model="gpt-5.4-mini"),
        ContextualRecallMetric(threshold=METRIC_THRESHOLD, model="gpt-5.4-mini"),
        ContextualRelevancyMetric(threshold=METRIC_THRESHOLD, model="gpt-5.4-mini"),
        AnswerRelevancyMetric(threshold=METRIC_THRESHOLD, model="gpt-5.4-mini"),
        FaithfulnessMetric(threshold=METRIC_THRESHOLD, model="gpt-5.4-mini"),
    ]

    # ── Run each golden through the pipeline ────────────────────────────
    # A fresh session_id per pair means a new Qdrant collection and a new
    # checkpointer thread, so each golden is evaluated against an isolated
    # copy of the paper — no cross-contamination from earlier queries.
    # The " as per the report..." suffix nudges the router toward the
    # retrieve branch instead of direct_answer.
    test_cases = []
    for pair in pairs:
        session_id = f"evaluation_session_{uuid4()}"
        add_paper(docs, session_id)

        query = pair["input"] + " as per the report in knowledge base"
        answer, retrieval_context = run_rag_query(graph, query, session_id)
        test_cases.append(
            LLMTestCase(
                input=pair["input"],
                actual_output=answer,
                expected_output=pair["expected_output"],
                retrieval_context=cast(list, retrieval_context),
            )
        )

    # ── Score all test cases in parallel ────────────────────────────────
    # `max_concurrent=3` caps in-flight LLM calls to stay under OpenAI's
    # rate limits; `throttle_value=5` adds spacing between requests so a
    # burst of parallel metric calls doesn't trip the tier's TPM ceiling.
    results = evaluate(
        test_cases,
        metrics,
        async_config=AsyncConfig(max_concurrent=3, throttle_value=5),
    )

    # ── Flatten results into a JSON-friendly summary ────────────────────
    # DeepEval's TestResult objects aren't directly serializable; we pull
    # out the fields that matter for a regression diff (per-metric score,
    # pass verdict, and the reason string the judge model produced).
    summary = []
    for test_result in results.test_results:
        summary.append({
            "input": test_result.input,
            "actual_output": test_result.actual_output,
            "success": test_result.success,
            "metrics": [
                {
                    "name": m.name,
                    "score": m.score,
                    "passed": m.success,
                    "reason": m.reason,
                }
                for m in (test_result.metrics_data or [])
            ],
        })

    # ── Persist and report ──────────────────────────────────────────────
    # Written to `eval_results.json` in the CWD so it lands next to
    # `goldens.json` — one place to look for the latest run's output.
    results_path = Path("eval_results.json")
    results_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults saved to {results_path}.")


if __name__ == "__main__":
    main()

#Note: for Relevancy here we are checking by combining all the documents, but you can check each chink after retrival, it improves latency but noise will be removed.
    """
    ContextualRelevancyMetric = (sentences in context
   that are relevant to the input) / (total
  sentences in context). A 0.65 means ~35% of what
  your retriever returns is noise. The likely
  culprits and fixes, in order of expected impact:

  1. Chunks are too large — biggest single lever

  CHUNK_SIZE=1000 with CHUNK_OVERLAP=200
  (backend/paper_loader.py:13-14) means each
  retrieved chunk carries a lot of unrelated
  sentences that drag the score down. Try 500 / 100
   (or even 350 / 50) for research-report content:

  CHUNK_SIZE = 500
  CHUNK_OVERLAP = 100

  Expect the biggest single-step improvement here.
  Regenerate goldens.json after changing.

  2. Retrieve fewer chunks

  Right now the agent LLM picks k; if it picks 4–5
  you're diluting. Two options:
  - Cap the schema at k=3 in RetriverInput so the
  agent can't over-fetch. 
  - Or drop vector_store.search's default from k=4
  to k=3 (backend/vector_store.py:120).
  
  3. Add a reranker between retrieval and answer

  Retrieve top-8 with dense embeddings, then rerank
   with a cross-encoder or LLM, keep top-3.
  Cheapest option is Cohere Rerank or a small
  LLM-judge step. This is the single most effective
   fix for "chunks look related but aren't tightly
  relevant":

  # after vs_search returns docs
  from langchain.retrievers.document_compressors
  import LLMChainFilter
  filtered = LLMChainFilter.from_llm(llm).compress_
  documents(docs, query)

  4. Use MMR instead of pure similarity

  similarity_search returns near-duplicates when
  overlap is high. Switch to Maximal Marginal
  Relevance to diversify:

  # backend/vector_store.py:129
  return get_vectorstore(session_id).max_marginal_r
  elevance_search(
      query, k=k, fetch_k=k*3, lambda_mult=0.5
  )

  5. Upgrade the embedding model

  text-embedding-3-small is fine but
  text-embedding-3-large (3072-dim) meaningfully
  improves retrieval precision. Would need to drop
  the collection and re-embed (also bump
  EMBEDDING_DIM = 3072 in vector_store.py:15).

  6. Structure-aware chunking for PDFs

  The generic RecursiveCharacterTextSplitter cuts
  across sections. For research reports, a
  heading-aware splitter (or PyMuPDF's
  page/paragraph structure) keeps chunks
  semantically cohesive — less noise per chunk.

  7. Query-side: don't append the suffix

  evaluate.py:105 adds " as per the report in 
  knowledge base" to every query. That extra phrase
   gets embedded too and pulls the vector toward
  generic report-language chunks. Drop it and let
  your router handle intent.

  Recommended quick pass

  Do 1 + 2 + 4 first — they're all sub-15-minute
  changes. If you're still under 0.7 after that,
  add 3 (reranker). I'd hold off on 5 (re-embedding
   cost) until you've exhausted the free wins.

    """