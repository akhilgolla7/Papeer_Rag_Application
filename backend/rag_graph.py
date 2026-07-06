import os
import sqlite3
import warnings
from datetime import date
from typing import Annotated, Literal, cast

warnings.filterwarnings('ignore', message='The default value of `allowed objects`')

from dotenv import load_dotenv
from langchain_core.documents import Document

load_dotenv()
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import InjectedToolCallId, tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.prebuilt import InjectedState, ToolNode, tools_condition
from langgraph.types import Command
from pydantic import BaseModel, Field
from tavily import TavilyClient

from backend.models import ClaimVerificationResult, RelevancyDecision, RouterDecision
from backend.vector_store import search as vs_search

llm = ChatOpenAI(model="gpt-5.4-mini")

#------------------------ Rag State --------------------------
class RagState(MessagesState):
    """
    State for the RAG graph.
    """
    session_id: str
    query: str
    route: str | None
    retrieved_docs: list[Document]
    retrieval_attempts: int
    claim_verdict: str | None # checks weather claim is still_true/outdated/superseded
    claim_source: str | None
    superseding_papers: list[dict] | None
    answer: str | None
    is_relevant: bool | None # checks context is relevant to the given query or not
    rewrite_count: int
    
#-- Router Decision --------------------------

ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a routing assistant for a research paper Q&A system. "
        "Classify the user query into exactly one of three categories:\n\n"
        "  retrieve — Use this for TWO types of questions:\n"
        "    (a) Questions about the content of uploaded research papers "
        "(e.g. methods, results, conclusions, authors).\n"
        "    (b) Questions that require live or current information that cannot be "
        "answered from general knowledge alone — such as current events, today's weather, "
        "live prices, recent news, or anything where the answer changes over time "
        "(e.g. 'Who is the current president?', 'What is the price of gold today?', "
        "'What is the weather in Delhi?').\n"
        "  verify_claim — The user wants to check whether a specific claim or finding "
        "from a paper is still accurate or has been superseded.\n"
        "  direct_answer — A stable general knowledge question answerable from training data "
        "with no retrieval needed (e.g. 'What is softmax?', 'Who invented the transformer?', "
        "'Explain backpropagation.').\n\n"
        "When in doubt between retrieve and direct_answer, prefer retrieve.\n\n"
        "Return only the route field.",
    ),
    ("human", "{query}"),
])

router_chain = ROUTER_PROMPT | llm.with_structured_output(RouterDecision)

def router_node(state: RagState)-> dict:
    """
    Node to route the query to the appropriate path based on the user's input.
    """
    query = state['messages'][-1].content if state['messages'] else state['query']
    decision = cast(RouterDecision, router_chain.invoke({"query": query}))
    # state.route = decision.route
    # return state.dict()
    return {"route": decision.route}

#------------ Tool Schema ------------------------------------------------------

class RetriverInput(BaseModel):
    query: str = Field(description="The semantic query to search research paper chunks")
    k: int = Field(default=4, gt=1, le=10, description="Number of chunks to retrieve")

class WebSearchInput(BaseModel):
    optimized_query: str = Field(
        description=(
            "The query rewritten and optimized for web search. "
            "For time-sensitive questions (today's scores, current prices, breaking news), "
            "include the current year and, when relevant, the month/date."
        )
    )
    max_results: int = Field(default=3, gt=1, le=10, description="Number of web search results to return")
    time_range: Literal["day", "week", "month", "year"] | None = Field(
        default=None,
        description=(
            "Restrict results to this recency window. "
            "Use 'day' for today's/live info (scores, weather, prices), "
            "'week' for recent news, 'month' for last-30-day context, "
            "'year' for anything up to 12 months old. "
            "Leave null for evergreen/reference questions where recency doesn't matter."
        ),
    )
    topic: Literal["general", "news", "finance"] = Field(
        default="general",
        description=(
            "Tavily search topic. Use 'news' for current events, sports results, breaking stories; "
            "'finance' for prices/markets; 'general' for everything else."
        ),
    )

#------ Tools -----------------------------------------------------------------------------

'''
Retrieve relevant research paper chunks from the vector store.
The tool takes a semantic query and returns the top k relevant chunks from the vector store.
The retrieved chunks are then added to the state of the graph.
If no relevant chunks are found, a message is returned indicating that no relevant documents were found in
'''
@tool(args_schema=RetriverInput)
def retrieve_from_vectorstore(
    query: str,
    k: int,
    session_id: Annotated[str, InjectedState("session_id")], #inject session_id from state
    current_docs: Annotated[list, InjectedState("retrieved_docs")],
    tool_call_id: Annotated[str, InjectedToolCallId] # when agent calls a tool, it adds a unique tool_call_id(in input parameters) for that call. This id is used to track the tool call(checks tool_id when tool generated response to verify) and its output in the graph.
    )->list:

    """
    Tool to retrieve relevant research paper chunks from the vector store.
    """
    docs = vs_search(query=query, session_id=session_id, k=k)
    if not docs:
        #mandatory to pass tool_call_id in the ToolMessage, so that the graph can track the tool call and its output.
        return [ToolMessage(content=f"No relevant documents found in the vector store.",
                             tool_call_id=tool_call_id,)]
    summary=f'Retrived {len(docs)} docs from vector store'
    return [ToolMessage(content=summary, tool_call_id=tool_call_id,),
            Command(update={'retrieved_docs': (current_docs or []) + docs})] # from outside of the node, with Command we can update the state of the graph from inside the tool. Here we are updating the retrieved_docs in the state with the newly retrieved docs.


'''
for web search, we are using Tavily API to perform the search.
The tool takes an optimized query and returns the top k results from the web search.
The results are then converted into Document objects and added to the state of the graph.
 If no results are found, a message is returned indicating that no relevant web search results were found.
'''
@tool(args_schema=WebSearchInput)
def web_search(
    optimized_query: str,
    max_results: int,
    current_docs: Annotated[list, InjectedState("retrieved_docs")],
    tool_call_id: Annotated[str, InjectedToolCallId],
    time_range: str | None = None,
    topic: str = "general",
    )->list:
    """
    Tool to perform a web search for relevant information using Tavily.
    """
    client = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))
    search_kwargs: dict = {"max_results": max_results, "topic": topic}
    if time_range:
        search_kwargs["time_range"] = time_range
    results = client.search(optimized_query, **search_kwargs)
    if not results.get("results"):
        return [ToolMessage(content=f"No relevant web search results found.",
                             tool_call_id=tool_call_id,)]

    web_docs = [
        Document(
            page_content=r["content"],
            metadata={
                "title": r.get("title", "Web Result"),
                "url": r["url"],
                "source": "web_search",
            },
        )
        for r in results["results"]
    ]
    summary = f'Retrieved {len(web_docs)} docs from web search for {optimized_query}'
    
    return [ToolMessage(content=summary, tool_call_id=tool_call_id,),
            Command(update={'retrieved_docs': (current_docs or []) + web_docs})]


#-------- Retrival Agent Singleton--------------------------------------------------------------

RETRIEVAL_TOOLS = [retrieve_from_vectorstore, web_search]
retrieval_llm = llm.bind_tools(RETRIEVAL_TOOLS, parallel_tool_calls=False)
base_tool_node =ToolNode(RETRIEVAL_TOOLS)

def _retrieve_system_prompt() -> str:
    today = date.today().isoformat()
    return (
        f"You are a research assistant gathering context to answer a user's question. "
        f"Today's date is {today}. Use this as ground truth for any question involving "
        f"'today', 'now', 'current', 'this week/month/year', or similar time references — "
        f"your own training data may be older than this date.\n\n"
        "You have two tools available and full control over how you use them:\n\n"
        "1. retrieve_from_vectorstore — searches the uploaded paper collection.\n"
        "   You decide:\n"
        "   - query: the semantic search query (phrase it to best match relevant paper chunks)\n"
        "   - k: how many chunks to retrieve (1–10; use more for broad questions, fewer for specific ones)\n\n"
        "2. web_search — searches the live web via Tavily.\n"
        "   You decide:\n"
        "   - optimized_query: rewrite the user's question as a concise, keyword-rich web search query. "
        f"For time-sensitive questions, ALWAYS include the current year ({today[:4]}) and, when "
        "relevant, the month or full date so results aren't from prior years.\n"
        "   - max_results: how many results to fetch (1–10)\n"
        "   - time_range: 'day' for today's info (live scores, breaking news), 'week' for "
        "recent news, 'month' for last-30-day context, 'year' for anything up to 12 months old. "
        "Leave null only for evergreen/reference questions.\n"
        "   - topic: 'news' for current events / sports / breaking stories, 'finance' for "
        "prices/markets, 'general' for everything else.\n\n"
        "Choose the right source based on the question:\n"
        "- Questions about the uploaded papers → use retrieve_from_vectorstore\n"
        "- Questions about current events, recent developments, or supplementary information → use web_search\n"
        "- Call only one tool per turn.\n\n"
        "Do NOT produce a final answer. Only call tools to collect context."
    )


#------- Relevancy Check --------------------------------------------------------------

"""
Here, I am giving the entire retrieved context(docs) to an LLM,instead of checking each chunk individually to reduce latency and cost.
The LLM will check the relevancy of the entire context to the given query and return a boolean value indicating whether the context is relevant or not.
"""
RELEVANCY_CHECK_SYSTEM = (
    "You are evaluating whether retrieved document chunks are relevant enough "
    "to answer a user's question about research papers.\n\n"
    "Return is_relevant=true if the chunks contain information that meaningfully "
    "addresses the question — even partially. "
    "Return is_relevant=false only if the chunks are clearly off-topic or contain "
    "no useful information.\n\nBe lenient: if there is any substantive overlap, return true."
)

relevancy_llm = llm.with_structured_output(RelevancyDecision)

QUERY_REWRITE_SYSTEM = (
    "You are a query rewriting assistant for a research paper retrieval system. "
    "The previous query failed to retrieve relevant document chunks. "
    "Rewrite the query using more specific or alternative terminology, "
    "domain-specific keywords, or a narrower sub-question.\n\n"
    "Return ONLY the rewritten query as plain text. No explanation, no preamble."
)

#---------- Nodes --------------------------------------------------------------

def agent_node(state: RagState) -> dict:
    """
    Node to run the retrieval agent, which gathers context for answering the user's question.
    """

    '''
    check if the current_attempts is greater than or equal to MAX_RETRIEVAL_ATTEMPTS. If it is, use the regular llm for final answer generation. Otherwise, use the retrieval_llm for context gathering.
    1. If the retrieval agent has already made the maximum number of retrieval attempts, it will switch to the llm for final answer generation.
    2. If the retrieval agent has not yet reached the maximum number of retrieval attempts, it will continue using the retrieval_llm to gather context from the tools.
    3. The retrieval_llm is designed to call the retrieval tools (retrieve_from_vectorstore and web_search) to gather relevant context for answering the user's question.
    4. The llm is used for generating the final answer once sufficient context has been gathered or if the maximum number of retrieval attempts has been reached.
    '''
    current_attempts = state['retrieval_attempts'] or 0
    
    lm = llm if current_attempts >= MAX_RETRIEVAL_ATTEMPTS else retrieval_llm
    '''
    Messages are constructed by prepending a system message (RETRIEVE_SYSTEM) to the existing messages in the state.
    The system message provides instructions to the retrieval agent on how to gather context for answering the user's question.
    The agent's response is then generated by invoking the selected language model (lm) with the constructed messages.
    The updates dictionary is created to store the agent's response in the state, and if the response includes any tool calls, the number of retrieval attempts is incremented by 1.
    Finally, the function returns the updates dictionary containing the updated state.
    '''
    messages = [{'role':'system', 'content': _retrieve_system_prompt()}] + state['messages']
    response = lm.invoke(messages)
    updates: dict = {'messages': [response]}  # store the agent's response in the state
    if getattr(response,'tool_calls', None):
        updates['retrieval_attempts'] = current_attempts + 1
    return updates




def relevancy_check_node(state: RagState) -> dict:
    """
    Node to check the relevancy of the retrieved context to the user's query.
    """
    query = state['query']
    docs = state['retrieved_docs'] or []
    if not docs:
        return {'is_relevant': False}
    
    # Combine the content of all retrieved documents into a single string for relevancy checking
    doc_snippets = "\n\n".join(doc.page_content[:300] for doc in docs[0:3])  # Limit to first 3 docs for relevancy check to reduce token usage
    
    # Create a prompt for the relevancy check
    prompt = f"User Query: {query}\n\nRetrieved Content:\n{doc_snippets}\n\n Are these retrieved document chunks relevant to the user's query?"
    
    # Invoke the LLM to check relevancy
    decision = cast(RelevancyDecision, relevancy_llm.invoke([
        {'role': 'system', 'content': RELEVANCY_CHECK_SYSTEM},
        {'role': 'user', 'content': prompt}
         ]))
    
    return {"is_relevant": decision.is_relevant}



def query_rewrite_node(state: RagState) -> dict:
    """
    Node to rewrite the user's query for better retrieval results.
    """
    original_query = state['query']
    rewrite_count = state.get('rewrite_count', 0)

    # Create a prompt for the query rewriting
    prompt = f"Original Query: {original_query}\n\nPlease rewrite this query to improve retrieval results."
    
    # Invoke the LLM to rewrite the query
    response = llm.invoke([
        {'role': 'system', 'content': QUERY_REWRITE_SYSTEM},
        {'role': 'user', 'content': prompt}
         ])

    '''
    The response from the LLM can be in different formats, such as a string or a list of blocks.
    The code checks the type of the response content and extracts the rewritten query accordingly.
    If the content is a string, it is stripped of whitespace and used as the rewritten query.
      If the content is a list, it concatenates the text from each block to form the rewritten
        query. If the content is neither a string nor a list, it defaults to using the original query.
    '''
    content = getattr(response, 'content', None)
    if isinstance(content, str):
        rewritten_query = content.strip() or original_query
    elif isinstance(content, list):
        rewritten_query = "".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in content
        ).strip() or original_query
    else:
        rewritten_query = original_query
    
    return {
        'messages':[HumanMessage(content=rewritten_query)],
        'query': rewritten_query,
        'retrieved_docs': [],  # Clear previously retrieved documents
        'retrieval_attempts': 0,  # Reset retrieval attempts
        'rewrite_count': rewrite_count + 1,
        'is_relevant': None  # Reset relevancy check
        }

CLAIM_ANALYSIS_PROMPT = (
    "You are a research fact-checker. Given a claim from a research paper and "
    "a set of recent web and arXiv search results, determine:\n"
    "1. Has this claim been superseded, significantly challenged, or updated by more recent work?\n"
    "2. Identify up to 3 papers from the provided results that supersede or update the claim.\n\n"
    "Rules:\n"
    "- Use ONLY titles and URLs that appear verbatim in the provided search results.\n"
    "- Prefer arXiv paper links (arxiv.org) over general web links when available.\n"
    "- For each superseding paper, write one sentence explaining how it supersedes the claim.\n"
    "- If the claim still holds, set is_superseded=false and return an empty superseding_papers list.\n"
    "- verdict_summary should be 1-2 sentences suitable for display to the user."
)

verification_llm = llm.with_structured_output(ClaimVerificationResult)

def verify_claim_node(state: RagState) -> dict:
    """
    Node to verify a claim from a research paper against recent web and arXiv search results.
    """
    claim = state['messages'][-1].content if state['messages'] else state['query']
    tavily_client = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))

    """
    Perform a web search using Tavily to find recent research that may supersede the claim.
    The search query is constructed to look for recent research that may challenge or update the claim.
    The results are limited to a maximum of 5 to reduce token usage and focus on the most relevant papers.
    """
    general_results = tavily_client.search(
        f"recent research superseding {claim}", max_results=5).get("results", [])

    """
    Perform an arXiv search using Tavily to find recent papers that may supersede the claim.
    The search query is constructed to look for papers on arXiv that may challenge or update the claim.
    The results are limited to a maximum of 5 to reduce token usage and focus on the most relevant papers.
    """
    arxiv_results = tavily_client.search(
        f"site:arxiv.org {claim}", max_results=5).get("results", [])

    
    lines = ["=== General Web Search Results ==="]
    for r in general_results:
        lines.append(f"Title: {r.get('title', '')}) \n\n" 
                     f"URL: {r.get('url', '')}\n\n"
                     f"Content: {r.get('content', '')[:300]}\n\n")

    
    lines.append("=== arXiv Search Results ===")
    for r in arxiv_results:
        lines.append(f"Title: {r.get('title', '')}) \n\n" 
                     f"URL: {r.get('url', '')}\n\n"
                     f"Content: {r.get('content', '')[:300]}\n\n")

    context = "\n".join(lines)

    prompt = (
        f"{CLAIM_ANALYSIS_PROMPT}\n\n"
        f"Claim to verify: {claim}\n\n"
        f"Search Results: {context}\n\n"
    )

    result = cast(ClaimVerificationResult, verification_llm.invoke([
        {'role': 'user', 'content': prompt}
         ]))

    papers_dict = [p.model_dump() for p in result.superseding_papers[:3]]
    
    return {
        "claim_verdict": result.verdict_summary,
        "claim_source": papers_dict[0]['url'] if papers_dict else None,
        "superseding_papers": papers_dict
    }

def generate_answer_node(state: RagState) -> dict:
    """
    Terminal node that produces the user-facing answer based on the route
    taken through the graph.

    Three branches:
      - `retrieve`: build an answer from the collected `retrieved_docs`.
        If the relevancy check ultimately failed and we already tried to
        rewrite the query, we surface an honest "couldn't find relevant
        info" message instead of hallucinating one from thin context.
      - `verify_claim`: format the structured verification verdict + any
        superseding papers into a Markdown block for display.
      - `direct_answer`: answer straight from the LLM's own knowledge (no
        retrieval was needed).

    Why one node instead of three: keeping the final "write the answer"
    step in a single place makes it easy to attach an `AIMessage` to the
    message history exactly once, which the checkpointer relies on to
    keep session history consistent across turns.
    """
    route = state['route']
    query = state['query']

    if route == 'retrieve':
        if state.get('is_relevant') is False and state.get('rewrite_count',0) >=1:
            answer = ("I couldn't find information that answers your question — "
                "neither in the papers you've uploaded nor in a live web search. "
                "Try rephrasing, or upload a paper that's more likely to cover it.")
        else:
            docs = state.get('retrieved_docs') or []
            if not docs:
                answer = ("I couldn't find any information to answer that. "
                    "Try rephrasing your question, or upload a paper on the topic.")
            else:
                reference = "\n\n---\n\n".join(doc.page_content for doc in docs)
                answer_system = (
                    "You are a knowledgeable research assistant answering the user's question directly. "
                    "You will be given reference material to draw from. Follow these rules strictly:\n"
                    "1. Answer the question naturally, as if the facts are your own knowledge. "
                    "Do NOT say 'the context', 'the documents', 'the retrieved information', "
                    "'based on the passage', 'no information is provided', or refer to source material at all.\n"
                    "2. If the reference material clearly answers the question, give a direct, "
                    "confident answer.\n"
                    "3. If the reference material is on a related topic but does NOT answer the exact "
                    "question asked, state plainly what actually happened (per the material), then "
                    "acknowledge you don't have information about the specific thing they asked. "
                    "Do this without any meta-commentary about documents or sources.\n"
                    "4. Never invent facts that aren't supported by the reference material. "
                    "For time-sensitive claims, prefer the most recent-looking information."
                )
                answer_user = (
                    f"Reference material:\n{reference}\n\n"
                    f"User's question: {query}"
                )
                raw = llm.invoke([
                    {"role": "system", "content": answer_system},
                    {"role": "user", "content": answer_user},
                ]).content
                body = raw if isinstance(raw, str) else str(raw)

                seen_urls: set[str] = set()
                sources: list[tuple[str, str]] = []
                for d in docs:
                    meta = getattr(d, "metadata", {}) or {}
                    url = meta.get("url") or ""
                    title = meta.get("title") or url or "Source"
                    if url and url in seen_urls:
                        continue
                    if url:
                        seen_urls.add(url)
                    sources.append((title, url))
                if sources:
                    src_lines = "\n".join(
                        f"- [{t}]({u})" if u else f"- {t}"
                        for t, u in sources[:5]
                    )
                    answer = f"{body}\n\n---\n**Sources:**\n{src_lines}"
                else:
                    answer = body
    elif route == 'verify_claim':
        verdict = state.get("claim_verdict",'')
        papers = state.get('superseding_papers') or []
        claim_text = state['query']
        if papers:
            papers_block = "\n\n".join(
                f"{i + 1}. **{p['title']}**\n   {p['summary']}\n   Link: {p['url']}"
                for i, p in enumerate(papers)
            )
            answer = (
                f"**Claim Verification Result**\n\n"
                f"> {claim_text}\n\n"
                f"**Verdict:** {verdict}\n\n"
                f"**Superseding Papers:**\n\n{papers_block}\n\n"
                f"---\n"
                f"*You can load any of these papers into your knowledge base "
                f"to continue your research with the latest findings.*"
            )
        else:
            answer = (
                f"**Claim Verification Result**\n\n"
                f"> {claim_text}\n\n"
                f"**Verdict:** {verdict}\n\n"
                f"*No papers directly superseding this claim were found in recent literature.*"
            )

    else:  # direct_answer
        direct_system = (
            "You are a knowledgeable assistant. Answer the user's question directly and "
            "conversationally. Do not mention that no sources were consulted, do not add "
            "meta-commentary about the question type, and don't include disclaimers unless "
            "the answer genuinely requires one."
        )
        raw = llm.invoke([
            {"role": "system", "content": direct_system},
            {"role": "user", "content": query},
        ]).content
        answer = raw if isinstance(raw, str) else str(raw)

    return {"answer": answer, "messages": [AIMessage(content=answer)]}


#----- Graph ------------------------------------------------------------------

MAX_RETRIEVAL_ATTEMPTS = 3

def route_query(state: RagState) -> str:
    """
    Edge function for the router node.

    Returns the `route` field the router LLM wrote into state, which the
    conditional edge maps to `agent_node`, `verify_claim`, or
    `generate_answer`. Kept as a tiny function (rather than an inline lambda)
    so LangGraph's introspection shows a meaningful name in traces.
    """
    return state["route"]

def agent_routing(state: RagState) -> str:
    """
    Decide what runs after the retrieval agent responds.

    Priority order:
      1. If the agent produced tool calls, run them first — otherwise the
         checkpointer would persist an AIMessage with unresolved tool_calls
         and every future turn in that session would fail schema validation.
      2. If we've hit `MAX_RETRIEVAL_ATTEMPTS`, bail out and try to answer
         with whatever context we've got, to prevent an infinite tool loop.
      3. Otherwise, go check whether the docs we collected are actually
         relevant before spending tokens on answer generation.
    """
    tc = tools_condition(cast(dict, state))
    if tc == 'tools':
        return 'retrieval'
    if state.get('retrieval_attempts',0) >= MAX_RETRIEVAL_ATTEMPTS:
        return 'generate_answer'
    return 'relevancy_check'


def after_relevancy_routing(state: RagState) -> str:
    """
    Route after the relevancy-check node.

    If the retrieved chunks were judged relevant, proceed straight to answer
    generation. Otherwise give the query one rewrite attempt (bounded by
    `rewrite_count`) before giving up and letting `generate_answer_node`
    surface the "couldn't find relevant info" fallback. Bounding the rewrite
    loop is what keeps the graph guaranteed to terminate.
    """
    if state.get("is_relevant", False):
        return "generate_answer"
    if state.get("rewrite_count", 0) < 1:
        return "query_rewrite"
    return "generate_answer"


def build_graph(db_path: str = "checkpoints.db"):
    """
    Assemble the compiled LangGraph state machine used by the Streamlit app.

    Wires every node (`router`, `agent_node`, `retrieval`, `relevancy_check`,
    `query_rewrite`, `verify_claim`, `generate_answer`) and every conditional
    edge (`route_query`, `agent_routing`, `after_relevancy_routing`) into a
    single graph, then attaches a SQLite checkpointer keyed by `thread_id`
    so each Streamlit session's conversation history and intermediate state
    survive reruns and browser refreshes.

    Cached at the app layer with `@st.cache_resource` so the graph is built
    (and the SQLite connection opened) only once per process.
    """
    conn = sqlite3.connect(db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    graph = StateGraph(RagState)
    graph.add_node("router", router_node)
    graph.add_node("agent_node", agent_node)
    graph.add_node("retrieval", base_tool_node)
    graph.add_node("relevancy_check", relevancy_check_node)
    graph.add_node("query_rewrite", query_rewrite_node)
    graph.add_node("verify_claim", verify_claim_node)
    graph.add_node("generate_answer", generate_answer_node)

    graph.set_entry_point("router")

    graph.add_conditional_edges(
        "router",
        route_query,
        {
            "retrieve": "agent_node",
            "verify_claim": "verify_claim",
            "direct_answer": "generate_answer",
        },
    )

    graph.add_conditional_edges(
        "agent_node",
        agent_routing,
        {
            "retrieval": "retrieval",
            "relevancy_check": "relevancy_check",
            "generate_answer": "generate_answer",
        },
    )
    graph.add_edge("retrieval", "agent_node")

    graph.add_conditional_edges(
        "relevancy_check",
        after_relevancy_routing,
        {"query_rewrite": "query_rewrite", "generate_answer": "generate_answer"},
    )
    graph.add_edge("query_rewrite", "agent_node")

    graph.add_edge("verify_claim", "generate_answer")
    graph.add_edge("generate_answer", END)

    return graph.compile(checkpointer=checkpointer)



