import os
from typing import Generator, cast

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from tavily import TavilyClient

from backend.models import BtwRouteDecision

load_dotenv()

llm = ChatOpenAI(model="gpt-5-mini")


def handle_btw(query: str) -> Generator[str, None, None]:
    """
    Handle a `/btw` side-channel query outside the main RAG graph.

    First uses a small structured-output LLM call to decide whether the question
    needs live web results (recent events, prices, breaking news) or can be
    answered from the model's general knowledge. When a web search is needed,
    Tavily results are inlined into the system prompt as context along with
    source URLs; otherwise the model answers directly.

    Streams the answer chunk-by-chunk so the UI can render it as it arrives.
    Handling both string and structured (list-of-blocks) `chunk.content` shapes
    is required because different providers/models emit content differently.

    Why this exists:
        The `/btw` channel is intentionally isolated from the vector store and
        the session checkpointer — it lets the user ask off-topic questions
        without polluting the persisted research session state.
    """
    route_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Decide if answering this question requires a real-time web search (recent events, "
         "current prices, breaking news) or if your general knowledge is sufficient."),
        ("human", "{query}"),
    ])
    decision = cast(
        BtwRouteDecision,
        (route_prompt | llm.with_structured_output(BtwRouteDecision)).invoke({"query": query}),
    )

    if decision.needs_web_search:
        client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        results = client.search(query, max_results=3)
        context = "\n\n".join(r["content"] for r in results["results"])
        sources = "\n".join(f"- {r['url']}" for r in results["results"])

        messages = [
            {"role": "system",
             "content": "Answer the question using the web search results below. Be concise.\n\n"
                        f"Results:\n{context}\n\nSources:\n{sources}"},
            {"role": "user", "content": query},
        ]
    else:
        messages = [
            {"role": "system", "content": "Answer the question concisely from your general knowledge."},
            {"role": "user", "content": query},
        ]

    for chunk in llm.stream(messages):
        content = chunk.content
        if not content:
            continue
        if isinstance(content, str):
            yield content
        else:
            for block in content:
                if isinstance(block, str):
                    yield block
                elif isinstance(block, dict):
                    text = block.get("text")
                    if isinstance(text, str) and text:
                        yield text
