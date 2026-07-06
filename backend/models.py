from pydantic import BaseModel
from typing import Literal

class BtwRouteDecision(BaseModel):
    """
    Structured decision returned by the `/btw` side-channel router LLM.

    A single boolean is sufficient here because `/btw` has only two paths:
    either answer directly from general knowledge or fetch live web context
    via Tavily. Using a Pydantic model (instead of raw parsing) lets us bind
    it to `llm.with_structured_output(...)` so the model is forced to emit a
    JSON object with the right schema — no brittle string parsing needed.
    """
    needs_web_search: bool

class RouterDecision(BaseModel):
    """
    Structured decision returned by the top-level RAG router node.

    The `route` field is constrained to the three graph paths so the LLM
    cannot invent unknown routes. Restricting the type with `Literal` makes
    the downstream conditional edge in the graph safe to switch on: any
    value we receive is guaranteed to be one of the three edge labels.
    """
    route: Literal['retrieve', 'verify_claim', 'direct_answer']

class RelevancyDecision(BaseModel):
    """
    Structured verdict from the relevancy-check node.

    `is_relevant` drives whether the graph proceeds to answer generation or
    falls back to the query-rewrite loop. `reason` is captured so we can
    surface it in the debug state expander in the UI and diagnose bad
    retrievals without re-running the pipeline.
    """
    is_relevant: bool
    reason: str

class SupersedingPaper(BaseModel):
    """
    A single paper that supersedes or updates a claim under verification.

    Kept as its own model so the claim-verification LLM can emit a typed
    list of these. `title` and `url` must appear verbatim in the search
    results (the prompt enforces this); `summary` is the one-sentence
    justification the model writes for how this paper supersedes the claim.
    """
    title:str
    url:str
    summary: str

class ClaimVerificationResult(BaseModel):
    """
    Full structured result of the claim-verification node.

    `is_superseded` is the binary verdict, `verdict_summary` is a short
    human-readable explanation intended for display, and `superseding_papers`
    holds up to three supporting citations. Bundling all three into one
    structured output means we get an atomically consistent result — the
    verdict and its cited evidence come from the same LLM call.
    """
    is_superseded: bool
    verdict_summary: str
    superseding_papers: list[SupersedingPaper]
