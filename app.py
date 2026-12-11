"""FastAPI Application exposing 10 CrewAI multi-agent workflows.

Submission-ready backend compliant with college assignment specification.
Exposes POST endpoints /agent1 through /agent10 with standard schema:
Request:  {"input": "..."}
Response: {"output": "..."}
"""

import asyncio
from io import StringIO
import json
import logging
import math
import os
import re
import socket
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

logger = logging.getLogger("crewai_backend")

# Load local environment if present
load_dotenv()

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini/gemini-3.5-flash-lite")
GEMINI_TIMEOUT_MS = int(os.getenv("GEMINI_TIMEOUT_MS", "60000"))
AGENT_REQUEST_TIMEOUT_SECONDS = float(os.getenv("AGENT_REQUEST_TIMEOUT", "120"))

# ---------------------------------------------------------------------------
# Input Validation Helpers (from improved implementation)
# ---------------------------------------------------------------------------
def required(payload: Dict[str, Any], field: str) -> Any:
    """Extract required field from payload with strict validation."""
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")
    val = payload.get(field)
    if val is None or (isinstance(val, str) and not val.strip()) or (isinstance(val, (list, dict)) and not val):
        raise ValueError(f"'{field}' is required.")
    return val


def required_str(payload: Dict[str, Any], field: str) -> str:
    """Extract required string field from payload."""
    val = required(payload, field)
    if not isinstance(val, str):
        raise ValueError(f"'{field}' must be a non-empty string.")
    return val.strip()


def clean_json_values(obj: Any) -> Any:
    """Convert numpy/pandas scalars and NaN/Inf floats into JSON-compliant Python values.
    Prevents serialization errors and invalid numeric data."""
    if isinstance(obj, dict):
        return {str(k): clean_json_values(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean_json_values(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (bytes, str)):
        obj = obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj

# ---------------------------------------------------------------------------
# FastAPI App Initialization
# ---------------------------------------------------------------------------
app = FastAPI(
    title="CrewAI Multi-Agent Backend",
    description="Unified FastAPI backend exposing 10 autonomous multi-agent CrewAI systems.",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Request and Response Models
# ---------------------------------------------------------------------------
class AgentRequest(BaseModel):
    input: str = Field(..., min_length=1, description="Input prompt or text for the agent")

    model_config = {
        "json_schema_extra": {
            "example": {"input": "Explain the role of containerization in DevOps."}
        }
    }


class AgentResponse(BaseModel):
    output: str = Field(..., description="Generated agent result")

    model_config = {
        "json_schema_extra": {
            "example": {"output": "Containerization isolates applications..."}
        }
    }


# ---------------------------------------------------------------------------
# Gemini LLM Factory
# ---------------------------------------------------------------------------
def get_gemini_api_key() -> str:
    """Retrieve Gemini API key from environment without exposing secrets."""
    key = os.getenv("GEMINI_API_KEY")
    if not key or key.strip() == "" or key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Please set GEMINI_API_KEY in your environment."
        )
    return key.strip()


def get_llm(
    temperature: float = 0.2,
    max_tokens: Optional[int] = 4096,
    model: Optional[str] = None,
):
    """Instantiate a CrewAI LLM configured for Google Gemini with bounded timeouts and retries.
    Retries only on transient 503 errors, not on 429/quota exhaustion."""
    from crewai import LLM
    from google.genai import types

    api_key = get_gemini_api_key()
    selected_model = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)

    # Bound per-request HTTP timeout; retry only on transient 503, not 429/quota
    http_options = types.HttpOptions(
        timeout=GEMINI_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(
            attempts=2,
            initial_delay=0.5,
            max_delay=2.0,
            http_status_codes=[408, 500, 502],  # Transient errors only; exclude 429, 503
        ),
    )

    kwargs: Dict[str, Any] = {
        "model": selected_model,
        "api_key": api_key,
        "temperature": temperature,
        "client_params": {"http_options": http_options},
    }
    if max_tokens:
        kwargs["max_tokens"] = max_tokens

    return LLM(**kwargs)


def sanitize_error_message(message: str) -> str:
    """Redact potential API key patterns or sensitive query parameters from error text."""
    redacted = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED_KEY]", message)
    redacted = re.sub(r"([?&]key=)[^&\s\"']+", r"\1[REDACTED]", redacted)
    return redacted


def is_upstream_api_error(exc: Exception) -> bool:
    """Return True if an exception represents an upstream API quota, availability, or timeout error."""
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return True
    err_text = str(exc)
    err_upper = err_text.upper()
    return any(
        marker in err_text or marker in err_upper
        for marker in ("429", "503", "504", "RESOURCE_EXHAUSTED", "RATE LIMIT", "QUOTA", "UNAVAILABLE", "HIGH DEMAND", "DEADLINE_EXCEEDED", "SERVICE_UNAVAILABLE")
    )


def is_retryable_error(exc: Exception) -> bool:
    """Return True if error is retryable (transient 503, 504, timeout).
    Return False for 429 (quota), which should not be retried."""
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return True
    err_text = str(exc)
    # Only 503/504 are retryable; 429 means quota exhausted, don't retry
    return "503" in err_text or "504" in err_text or "UNAVAILABLE" in err_text.upper()


def handle_agent_exception(agent_label: str, exc: Exception) -> HTTPException:
    """Map application, timeout, and upstream Gemini errors to safe HTTP responses.
    Distinguishes between quota exhaustion (don't retry) and transient failures (may retry)."""
    if isinstance(exc, ValueError):
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=sanitize_error_message(str(exc)),
        )

    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"{agent_label} timed out while processing the request. Please try again.",
        )

    err_text = str(exc)
    err_upper = err_text.upper()

    # Check for quota exhaustion (don't retry, return 429)
    if "429" in err_text or "RESOURCE_EXHAUSTED" in err_upper or "RATE LIMIT" in err_upper or "QUOTA" in err_upper:
        return HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"{agent_label} failed: Upstream Gemini API rate limit or quota exceeded (429). Please retry later.",
        )

    # Check for service unavailable (503, 504 may be retried by client)
    if "503" in err_text or "UNAVAILABLE" in err_upper or "HIGH DEMAND" in err_upper:
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"{agent_label} failed: Upstream Gemini service is temporarily unavailable (503). Please try again shortly.",
        )

    if "504" in err_text or "DEADLINE_EXCEEDED" in err_upper:
        return HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"{agent_label} failed: Upstream request deadline exceeded (504). Please try again.",
        )

    if isinstance(exc, RuntimeError):
        return HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=sanitize_error_message(err_text),
        )

    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"{agent_label} error: Request could not be completed due to an internal processing failure.",
    )


# ---------------------------------------------------------------------------
# Shared Custom Tools
# ---------------------------------------------------------------------------
def _search_duckduckgo_html(query: str, max_results: int = 4) -> str:
    """Fallback HTML scraping from DuckDuckGo when DDGS library is unavailable."""
    try:
        res = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            timeout=8,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        res.raise_for_status()
        soup = BeautifulSoup(res.text, "html.parser")
        items = []
        for block in soup.select(".result")[:max_results]:
            title_el = block.select_one(".result__title a")
            snippet_el = block.select_one(".result__snippet")
            title = title_el.get_text(" ", strip=True) if title_el else ""
            href = title_el.get("href", "") if title_el else ""
            snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""
            if title or snippet:
                items.append(f"{title} — {snippet} ({href})")
        return "\n".join(items) if items else ""
    except Exception:
        return ""


def _search_wikipedia(query: str, max_results: int = 4) -> str:
    """Fallback search using Wikipedia API for general knowledge queries."""
    try:
        res = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": max_results,
                "format": "json",
            },
            timeout=8,
            headers={"User-Agent": "CrewAIBackend/1.0"},
        )
        res.raise_for_status()
        hits = res.json().get("query", {}).get("search", [])
        items = []
        for h in hits[:max_results]:
            title = h.get("title", "")
            snippet = BeautifulSoup(h.get("snippet", ""), "html.parser").get_text(" ", strip=True)
            page_id = h.get("pageid")
            url = f"https://en.wikipedia.org/?curid={page_id}" if page_id else ""
            if title or snippet:
                items.append(f"{title} — {snippet} ({url})")
        return "\n".join(items) if items else ""
    except Exception:
        return ""


def perform_duckduckgo_search(query: str, max_results: int = 5, timeout: int = 10) -> str:
    """Search DuckDuckGo with multi-tier fallback: DDGS → HTML → Wikipedia.
    Returns formatted titles, snippets, and source URLs.
    Implements graceful degradation for reliability."""
    try:
        from ddgs import DDGS
        results = DDGS(timeout=timeout).text(query, max_results=max_results)
        if results:
            output = []
            for index, result in enumerate(results, start=1):
                output.append(
                    f"Result {index}\n"
                    f"Title: {result.get('title', 'N/A')}\n"
                    f"Snippet: {result.get('body', 'N/A')}\n"
                    f"URL: {result.get('href', 'N/A')}"
                )
            return "\n\n".join(output)
    except Exception as exc:
        logger.debug(f"DDGS search failed: {exc}")

    # Fallback to HTML scraping
    html_results = _search_duckduckgo_html(query, max_results=max_results)
    if html_results:
        return html_results

    # Final fallback to Wikipedia
    wiki_results = _search_wikipedia(query, max_results=max_results)
    if wiki_results:
        return wiki_results

    return "No search results found for this query."


# ---------------------------------------------------------------------------
# Agent 1: Blog Post Crew (Sequential)
# ---------------------------------------------------------------------------
async def run_agent1_blog_post(topic: str) -> str:
    from crewai import Agent, Crew, Process, Task
    from crewai.tools import tool

    clean_topic = topic.strip()
    if not clean_topic:
        raise ValueError("Please provide a valid topic for the blog post.")

    @tool("DuckDuckGo Search")
    def ddg_tool(query: str) -> str:
        """Search the web for information about the blog topic."""
        return perform_duckduckgo_search(query, max_results=3, timeout=10)

    llm = get_llm(temperature=0.2, max_tokens=2048)

    researcher = Agent(
        role="Research Specialist",
        goal="Research the given topic using web search and collect concise facts, insights, and source URLs.",
        backstory="You are a careful research specialist. You distinguish evidence from assumptions and never invent sources.",
        tools=[ddg_tool],
        llm=llm,
        verbose=False,
        max_iter=2,
        max_retry_limit=0,
    )

    writer = Agent(
        role="Professional Blog Writer",
        goal="Write an engaging blog post of approximately 500-600 words using the research provided.",
        backstory="You are a professional content writer who turns research into clear, engaging, well-structured articles.",
        llm=llm,
        verbose=False,
        max_iter=2,
        max_retry_limit=0,
    )

    editor = Agent(
        role="Blog Editor",
        goal="Edit the draft for readability, tone, structure, and factual consistency.",
        backstory="You are a meticulous editor. Preserve supported facts, remove unsupported claims, improve clarity, and output the polished article.",
        llm=llm,
        verbose=False,
        max_iter=2,
        max_retry_limit=0,
    )

    research_task = Task(
        description=(
            f"Research: {clean_topic}\n"
            "Run one focused web search and return 5-6 concise bullet points with key facts, examples, and up to 3 source URLs."
        ),
        expected_output="Concise bullet-point research notes with up to 3 source URLs.",
        agent=researcher,
    )

    writing_task = Task(
        description=(
            f"Write a ~500-600 word Markdown blog post about {clean_topic} using the research notes. "
            "Include a title, short intro, 2-3 headings, concrete examples, and a conclusion."
        ),
        expected_output="A concise Markdown blog post draft (~500-600 words) with title, headings, and conclusion.",
        agent=writer,
        context=[research_task],
    )

    editing_task = Task(
        description=(
            f"Polish the blog post draft about {clean_topic} for grammar, clarity, and factual consistency. "
            "Return the final edited Markdown article."
        ),
        expected_output="The final edited Markdown blog post ready for publication.",
        agent=editor,
        context=[writing_task],
    )

    crew = Crew(
        agents=[researcher, writer, editor],
        tasks=[research_task, writing_task, editing_task],
        process=Process.sequential,
        max_rpm=10,
        verbose=False,
    )

    result = await asyncio.to_thread(crew.kickoff, inputs={"topic": clean_topic})
    return str(result).strip()


# ---------------------------------------------------------------------------
# Agent 2: Competitor Analysis Crew (Hierarchical)
# ---------------------------------------------------------------------------
def parse_competitor_urls(input_text: str) -> List[str]:
    """Extract exactly 3 valid URLs from user input."""
    # Find all standard URLs
    urls = re.findall(r"https?://[^\s,;\"']+", input_text.strip())
    if len(urls) < 3:
        # Check if domains were entered without protocol (e.g. notion.so, coda.io, evernote.com)
        tokens = [t.strip().strip(",") for t in re.split(r"[\n,;\s]+", input_text.strip()) if t.strip()]
        for token in tokens:
            if "." in token and not token.startswith("http") and not token.startswith("@"):
                candidate = f"https://{token}"
                if candidate not in urls:
                    urls.append(candidate)

    if len(urls) < 3:
        raise ValueError(
            "Competitor Analysis requires exactly 3 competitor website URLs. "
            f"Found {len(urls)}: {urls}. Please provide 3 URLs separated by commas or newlines."
        )

    return urls[:3]


def _scrape_competitor_site(url: str, max_chars: int = 2500) -> str:
    """Scrape a single competitor URL once with graceful fallback on failure."""
    try:
        # Validate URL scheme and netloc
        parsed = urlparse(str(url).strip())
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid URL format: {url}. Must be http:// or https:// URL.")
        
        from crewai_tools import ScrapeWebsiteTool

        scraper = ScrapeWebsiteTool(website_url=url)
        scraped = scraper.run()
        text = str(scraped).strip() if scraped else ""
        if not text:
            return "No textual content extracted from website."
        return text[:max_chars]
    except ValueError as ve:
        return f"Invalid URL: {ve}"
    except Exception as exc:
        return f"Website scraping unavailable ({type(exc).__name__})."


def _fetch_competitor_news(url: str) -> str:
    """Fetch recent news and pricing context for a competitor domain via DuckDuckGo."""
    domain = urlparse(url).netloc or url
    return perform_duckduckgo_search(f"{domain} product features pricing news", max_results=3)


async def _prefetch_with_timeout(func, arg: str, label: str, timeout_s: float = 20.0) -> str:
    """Run a single prefetch call in a worker thread with a bounded timeout and graceful fallback."""
    try:
        return await asyncio.wait_for(asyncio.to_thread(func, arg), timeout=timeout_s)
    except (asyncio.TimeoutError, TimeoutError):
        return f"{label} timed out after {int(timeout_s)}s."
    except Exception as exc:
        return f"{label} unavailable ({type(exc).__name__})."


async def run_agent2_competitor_analysis(input_text: str) -> str:
    from crewai import Agent, Crew, Process, Task

    urls = parse_competitor_urls(input_text)
    formatted_urls = "\n".join(urls)

    # Pre-fetch website content and recent news once per URL concurrently with a 20s guard
    scrape_tasks = [_prefetch_with_timeout(_scrape_competitor_site, url, "Website scraping", 20.0) for url in urls]
    news_tasks = [_prefetch_with_timeout(_fetch_competitor_news, url, "News search", 20.0) for url in urls]
    gathered = await asyncio.gather(*scrape_tasks, *news_tasks)
    site_contents = gathered[: len(urls)]
    news_contents = gathered[len(urls) :]

    competitor_dossier = "\n\n---\n\n".join(
        f"## Competitor {idx + 1}: {url}\n"
        f"Website:\n{site_contents[idx]}\n\n"
        f"News:\n{news_contents[idx]}"
        for idx, url in enumerate(urls)
    )

    llm_analyst = get_llm(temperature=0.2, max_tokens=1536)
    llm_strategist = get_llm(temperature=0.2, max_tokens=2560)

    analyst = Agent(
        role="Competitive Research Analyst",
        goal="Extract concise, verified capabilities, pricing, and recent news for all 3 competitors.",
        backstory="You distill pre-collected competitor data into brief, factual research notes without inventing pricing.",
        llm=llm_analyst,
        max_iter=3,
        max_retry_limit=0,
        verbose=False,
    )

    strategist = Agent(
        role="Competitive Strategist",
        goal="Turn verified competitor notes into a structured Markdown report with comparison, SWOT, and takeaways.",
        backstory="You write concise, executive-ready competitive intelligence reports.",
        llm=llm_strategist,
        max_iter=3,
        max_retry_limit=0,
        verbose=False,
    )

    research_task = Task(
        description=(
            f"Competitors:\n{formatted_urls}\n\n"
            f"{competitor_dossier}\n\n"
            "Produce concise, structured bullet notes per competitor covering: "
            "1) core offerings & target market, 2) pricing tiers/models with source URLs (note unlisted enterprise plans), "
            "and 3) recent news/developments with URLs."
        ),
        expected_output="Concise, structured research notes for all 3 competitors.",
        agent=analyst,
    )

    strategy_task = Task(
        description=(
            f"Using the analyst notes for:\n{formatted_urls}\n\n"
            "Write a concise Markdown report with these exact 6 sections:\n"
            "1. Executive Summary\n"
            "2. Side-by-side Comparison (Markdown table: features, pricing model, target market)\n"
            "3. Pricing Breakdown with citations\n"
            "4. Recent News and Developments\n"
            "5. SWOT Analysis for each competitor\n"
            "6. Strategic Takeaways\n"
            "Use only verified facts; do not invent non-public pricing."
        ),
        expected_output="Complete 6-section Markdown competitor analysis report.",
        agent=strategist,
        context=[research_task],
    )

    crew = Crew(
        agents=[analyst, strategist],
        tasks=[research_task, strategy_task],
        process=Process.sequential,
        max_rpm=10,
        verbose=False,
    )

    result = await asyncio.to_thread(crew.kickoff, inputs={"competitors": formatted_urls})
    return str(result).strip()


# ---------------------------------------------------------------------------
# Agent 3: Meeting Notes Crew (Parallel Subtasks + Formatter)
# ---------------------------------------------------------------------------
async def run_agent3_meeting_notes(transcript: str) -> str:
    from crewai import Agent, Crew, Process, Task

    clean_transcript = transcript.strip()
    if len(clean_transcript) < 10:
        raise ValueError("Please provide a valid meeting transcript text (minimum 10 characters).")

    bounded_transcript = clean_transcript[:12000]
    llm_extract = get_llm(temperature=0.2, max_tokens=1024)
    llm_format = get_llm(temperature=0.2, max_tokens=2048)

    summarizer = Agent(
        role="Meeting Summarizer",
        goal="Summarize the meeting transcript in concise, impactful bullet points.",
        backstory="You extract key updates, milestones, and project goals from meeting records.",
        llm=llm_extract,
        max_iter=2,
        max_retry_limit=0,
        verbose=False,
    )

    action_finder = Agent(
        role="Action Item Extractor",
        goal="Identify every action item, responsible owner, and deadline from the transcript.",
        backstory="You track commitments accurately and never fabricate owners or deadlines.",
        llm=llm_extract,
        max_iter=2,
        max_retry_limit=0,
        verbose=False,
    )

    decision_logger = Agent(
        role="Decision Logger",
        goal="Document all confirmed decisions explicitly agreed upon during the meeting.",
        backstory="You maintain accurate decision logs and distinguish approved proposals from tentative ideas.",
        llm=llm_extract,
        max_iter=2,
        max_retry_limit=0,
        verbose=False,
    )

    formatter = Agent(
        role="Meeting Notes Formatter",
        goal="Combine the summary, action items, and decisions into a professional Markdown meeting record.",
        backstory="You format clean, actionable meeting minutes with clear Markdown tables.",
        llm=llm_format,
        max_iter=2,
        max_retry_limit=0,
        verbose=False,
    )

    summary_task = Task(
        description=f"Read the transcript:\n\n{bounded_transcript}\n\nSummarize the main discussion in 5 concise bullet points.",
        expected_output="Five concise bullet points summarizing the meeting.",
        agent=summarizer,
        async_execution=True,
    )

    action_task = Task(
        description=f"Extract all action items from the transcript:\n\n{bounded_transcript}\n\nList Task, Owner, and Deadline for each.",
        expected_output="A structured list of action items, owners, and deadlines.",
        agent=action_finder,
        async_execution=True,
    )

    decision_task = Task(
        description=f"Identify the decisions explicitly confirmed in the transcript:\n\n{bounded_transcript}",
        expected_output="A concise list of confirmed meeting decisions.",
        agent=decision_logger,
        async_execution=True,
    )

    format_task = Task(
        description="""
Combine the summary, action items, and decisions from the previous tasks into a complete Markdown report:
# Meeting Notes
## Executive Summary
## Key Discussion Points
## Action Items (Format as a Markdown table: Task | Owner | Deadline)
## Decisions Made
## Upcoming Milestones
Do not invent missing facts.
""",
        expected_output="A complete, professional Markdown meeting notes document with an action items table.",
        agent=formatter,
        context=[summary_task, action_task, decision_task],
    )

    crew = Crew(
        agents=[summarizer, action_finder, decision_logger, formatter],
        tasks=[summary_task, action_task, decision_task, format_task],
        process=Process.sequential,
        max_rpm=10,
        verbose=False,
    )

    result = await asyncio.to_thread(crew.kickoff, inputs={"transcript": bounded_transcript})
    return str(result).strip()


# ---------------------------------------------------------------------------
# Agent 4: Data Report Crew (Pandas Ground Truth + Verification)
# ---------------------------------------------------------------------------
def compute_ground_truth_metrics(df) -> Dict[str, Any]:
    """Calculate exact numerical metrics from dataframe to prevent hallucinated numbers."""
    import pandas as pd
    col_map = {col.lower().replace(" ", "_"): col for col in df.columns}

    units_col = col_map.get("units_sold") or col_map.get("units") or col_map.get("quantity")
    rev_col = col_map.get("revenue") or col_map.get("sales") or col_map.get("total_price")
    prod_col = col_map.get("product") or col_map.get("item")
    reg_col = col_map.get("region") or col_map.get("location") or col_map.get("territory")

    metrics: Dict[str, Any] = {"total_records": int(len(df))}

    if units_col and pd.api.types.is_numeric_dtype(df[units_col]):
        metrics["total_units_sold"] = int(df[units_col].sum())
        if prod_col:
            units_by_prod = df.groupby(prod_col)[units_col].sum()
            metrics["best_selling_product"] = str(units_by_prod.idxmax())
            metrics["best_selling_product_units"] = int(units_by_prod.max())
    else:
        metrics["total_units_sold"] = 0
        metrics["best_selling_product"] = "N/A"

    if rev_col and pd.api.types.is_numeric_dtype(df[rev_col]):
        metrics["total_revenue"] = float(df[rev_col].sum())
        metrics["average_revenue_per_record"] = float(df[rev_col].mean())
        if prod_col:
            rev_by_prod = df.groupby(prod_col)[rev_col].sum()
            metrics["highest_revenue_product"] = str(rev_by_prod.idxmax())
        if reg_col:
            rev_by_reg = df.groupby(reg_col)[rev_col].sum()
            metrics["highest_revenue_region"] = str(rev_by_reg.idxmax())
            metrics["highest_revenue_region_total"] = float(rev_by_reg.max())
    else:
        metrics["total_revenue"] = 0.0
        metrics["average_revenue_per_record"] = 0.0
        metrics["highest_revenue_product"] = "N/A"
        metrics["highest_revenue_region"] = "N/A"

    return metrics


async def run_agent4_data_report(csv_input: str) -> str:
    import pandas as pd
    from crewai import Agent, Crew, Process, Task

    clean_csv = csv_input.strip()
    if not clean_csv:
        raise ValueError("Please provide CSV data containing sales records.")

    try:
        df = pd.read_csv(StringIO(clean_csv))
    except Exception as e:
        raise ValueError(f"Could not parse CSV text: {e}")

    if df.empty or len(df.columns) < 2:
        raise ValueError("CSV data must contain at least 1 record and 2 columns with headers.")

    metrics = compute_ground_truth_metrics(df)
    llm_analyst = get_llm(temperature=0.2, max_tokens=1024)
    llm_report = get_llm(temperature=0.2, max_tokens=2048)

    data_analyst = Agent(
        role="Sales Data Analyst",
        goal="Produce an accurate, structured summary of sales statistics based on verified metrics.",
        backstory="You are a careful data analyst who works with verified numbers and never invents figures.",
        llm=llm_analyst,
        max_iter=2,
        max_retry_limit=0,
        verbose=False,
    )

    insight_writer = Agent(
        role="Business Insight Writer",
        goal="Translate sales statistics into clear business insights and practical recommendations.",
        backstory="You explain trends simply and offer data-backed recommendations.",
        llm=llm_report,
        max_iter=2,
        max_retry_limit=0,
        verbose=False,
    )

    reviewer = Agent(
        role="Sales Report Reviewer",
        goal="Audit the sales report for numerical accuracy, consistency, and sound recommendations.",
        backstory="You verify every number against ground-truth data and format the final report.",
        llm=llm_report,
        max_iter=2,
        max_retry_limit=0,
        verbose=False,
    )

    analysis_task = Task(
        description=f"Analyze the sales dataset with these verified metrics:\n{metrics}\nSummarize overall performance accurately.",
        expected_output="A structured summary of sales metrics.",
        agent=data_analyst,
    )

    insight_task = Task(
        description=f"""
Write a narrative business report using verified metrics:
{metrics}
Include:
1. Overall Sales Performance (Records, Units, Total Revenue, Average Revenue)
2. Product Highlights (Best-selling by units and highest revenue product)
3. Regional Performance (Top region and revenue)
4. Three practical business recommendations supported by the data.
Use only verified figures.
""",
        expected_output="A business report with findings and three data-supported recommendations.",
        agent=insight_writer,
        context=[analysis_task],
    )

    review_task = Task(
        description=f"""
Review the draft sales report against the verified numbers:\n{metrics}\n
Correct any discrepancy and format the final Markdown report with clear headings and bullet points.
""",
        expected_output="A reviewed, accurate, professional Markdown sales report.",
        agent=reviewer,
        context=[analysis_task, insight_task],
    )

    crew = Crew(
        agents=[data_analyst, insight_writer, reviewer],
        tasks=[analysis_task, insight_task, review_task],
        process=Process.sequential,
        max_rpm=10,
        verbose=False,
    )

    result = await asyncio.to_thread(crew.kickoff)
    return str(result).strip()


# ---------------------------------------------------------------------------
# Agent 5: Customer Support Flow (Event-Driven Classification & Routing)
# ---------------------------------------------------------------------------
class TicketState(BaseModel):
    ticket_text: str = ""
    category: str = ""
    priority: str = ""
    resolution: str = ""


async def run_agent5_customer_support(ticket_text: str) -> str:
    from crewai.flow.flow import Flow, listen, or_, router, start

    clean_text = ticket_text.strip()
    if not clean_text:
        raise ValueError("Customer support ticket description cannot be empty.")

    class CustomerSupportFlow(Flow[TicketState]):
        def __init__(self, ticket: str):
            super().__init__()
            self.initial_ticket = ticket

        @start()
        def receive_ticket(self):
            self.state.ticket_text = self.initial_ticket

        @listen(receive_ticket)
        def categorize_ticket(self):
            llm = get_llm(temperature=0.1, max_tokens=32)
            prompt = f"""
Classify this customer ticket into exactly ONE category:
- billing: payments, refunds, invoices, subscription charges
- account_access: passwords, login errors, locked accounts, 2FA
- other: technical bugs, general inquiries, feature requests

Return ONLY the single category name.
Ticket:
{self.state.ticket_text}
"""
            response = str(llm.call(prompt)).strip().lower()
            if "billing" in response:
                self.state.category = "billing"
            elif "account_access" in response or "account" in response or "login" in response:
                self.state.category = "account_access"
            else:
                self.state.category = "other"

        @router(categorize_ticket)
        def route_by_category(self):
            return self.state.category

        @listen("billing")
        def handle_billing(self):
            self.state.priority = "High"
            self.state.resolution = (
                "Billing Resolution: Verify transaction ID in payment gateway, "
                "review invoice status, and initiate refund or credit adjustment if applicable."
            )

        @listen("account_access")
        def handle_access(self):
            self.state.priority = "High"
            self.state.resolution = (
                "Account Access Resolution: Send secure password reset link, "
                "verify MFA recovery token, or unlock user record after identity confirmation."
            )

        @listen("other")
        def handle_other(self):
            self.state.priority = "Medium"
            self.state.resolution = (
                "General Support Resolution: Review reported system behavior, "
                "provide step-by-step troubleshooting, or escalate to engineering if a defect."
            )

        @listen(or_(handle_billing, handle_access, handle_other))
        def resolve_ticket(self):
            return {
                "category": self.state.category,
                "priority": self.state.priority,
                "resolution": self.state.resolution,
            }

    flow = CustomerSupportFlow(ticket=clean_text)
    await asyncio.to_thread(flow.kickoff)

    return (
        f"Support Ticket Triage Result:\n\n"
        f"- Ticket: {flow.state.ticket_text}\n"
        f"- Category: {flow.state.category}\n"
        f"- Priority: {flow.state.priority}\n\n"
        f"Recommended Resolution Protocol:\n{flow.state.resolution}"
    )


# ---------------------------------------------------------------------------
# Agent 6: Resume Screening Flow (Scoring & Routing)
# ---------------------------------------------------------------------------
class ResumeScreeningState(BaseModel):
    resume_text: str = ""
    score: Optional[int] = None
    explanation: str = ""
    strengths: List[str] = Field(default_factory=list)
    areas_to_improve: List[str] = Field(default_factory=list)
    status: str = ""
    summary_or_email: str = ""


async def run_agent6_resume_screening(resume_text: str) -> str:
    from crewai import Agent, Crew, Task
    from crewai.flow.flow import Flow, listen, router, start

    clean_text = resume_text.strip()
    if len(clean_text) < 20:
        raise ValueError("Please provide complete resume text (minimum 20 characters).")

    class ResumeScreeningFlow(Flow[ResumeScreeningState]):
        def __init__(self, text: str):
            super().__init__()
            self.initial_text = text

        @start()
        def load_resume(self):
            self.state.resume_text = self.initial_text

        @listen(load_resume)
        def score_resume(self):
            llm = get_llm(temperature=0.1, max_tokens=512)
            prompt = f"""
Evaluate the overall professional and technical quality of this resume on a scale from 0 to 10.
Consider clarity, demonstrated skills, practical experience, education, and achievements.
Use only evidence present in the resume.

RESUME:
{self.state.resume_text}

Return ONLY valid JSON:
{{
  "score": 8,
  "explanation": "Evidence-based justification",
  "strengths": ["strength 1", "strength 2"],
  "areas_to_improve": ["area 1", "area 2"]
}}
"""
            try:
                raw = str(llm.call(prompt)).strip()
                raw = raw.replace("```json", "").replace("```", "").strip()
                data = json.loads(raw)
                self.state.score = max(0, min(10, int(data.get("score", 5))))
                self.state.explanation = str(data.get("explanation", "Assessment complete."))
                self.state.strengths = [str(s) for s in data.get("strengths", [])]
                self.state.areas_to_improve = [str(a) for a in data.get("areas_to_improve", [])]
            except Exception as e:
                if is_upstream_api_error(e):
                    raise
                self.state.score = None
                self.state.explanation = f"Automated scoring encountered parsing error: {e}"

        @router(score_resume)
        def route_decision(self):
            if self.state.score is None:
                return "manual_review"
            if self.state.score >= 7:
                return "shortlist"
            return "reject"

        @listen("shortlist")
        def process_shortlist(self):
            llm = get_llm(temperature=0.2, max_tokens=1024)
            summary_agent = Agent(
                role="Talent Acquisition Lead",
                goal="Prepare an executive candidate summary highlighting verified strengths.",
                backstory="You prepare candidate profiles for hiring managers based strictly on resume evidence.",
                llm=llm,
                max_iter=2,
                max_retry_limit=0,
                verbose=False,
            )
            task = Task(
                description=f"Summarize this candidate's qualifications based on their resume:\n{self.state.resume_text}",
                expected_output="An executive candidate profile covering core competencies, standout projects, and recommendations.",
                agent=summary_agent,
            )
            crew = Crew(agents=[summary_agent], tasks=[task], max_rpm=10, verbose=False)
            self.state.summary_or_email = str(crew.kickoff()).strip()
            self.state.status = "Shortlisted for Interview"

        @listen("reject")
        def process_reject(self):
            llm = get_llm(temperature=0.2, max_tokens=512)
            prompt = f"""
Draft a polite, respectful candidate rejection email.
Do not disclose internal scores. Thank the candidate and encourage future applications.
Resume snippet: {self.state.resume_text[:400]}
"""
            self.state.summary_or_email = str(llm.call(prompt)).strip()
            self.state.status = "Rejection Email Drafted"

        @listen("manual_review")
        def process_manual(self):
            self.state.status = "Manual Review Required"
            self.state.summary_or_email = "Resume flagged for manual human evaluation."

    flow = ResumeScreeningFlow(text=clean_text)
    await asyncio.to_thread(flow.kickoff)

    strengths_str = "\n".join(f"- {s}" for s in flow.state.strengths) or "None listed"
    areas_str = "\n".join(f"- {a}" for a in flow.state.areas_to_improve) or "None listed"

    return (
        f"# Candidate Screening Result\n\n"
        f"- Status: {flow.state.status}\n"
        f"- Score: {flow.state.score}/10\n"
        f"- Evaluation: {flow.state.explanation}\n\n"
        f"### Demonstrated Strengths\n{strengths_str}\n\n"
        f"### Areas for Improvement\n{areas_str}\n\n"
        f"### Candidate Action / Details\n{flow.state.summary_or_email}"
    )


# ---------------------------------------------------------------------------
# Agent 7: Bug Triage Flow (Bug / Feature / Question Router)
# ---------------------------------------------------------------------------
class BugTriageState(BaseModel):
    title: str = ""
    body: str = ""
    issue_type: str = "question"
    reason: str = ""
    analysis: str = ""


async def run_agent7_bug_triage(input_text: str) -> str:
    from crewai import Agent, Crew, Task
    from crewai.flow.flow import Flow, listen, or_, router, start

    clean_input = input_text.strip()
    if not clean_input:
        raise ValueError("Please provide an issue description for triage.")

    # Parse title and body
    lines = clean_input.split("\n", 1)
    title = lines[0].strip()
    body = lines[1].strip() if len(lines) > 1 and lines[1].strip() else title

    class BugTriageFlow(Flow[BugTriageState]):
        def __init__(self, issue_title: str, issue_body: str):
            super().__init__()
            self.initial_title = issue_title
            self.initial_body = issue_body

        @start()
        def load_issue(self):
            self.state.title = self.initial_title
            self.state.body = self.initial_body

        @listen(load_issue)
        def classify_issue(self):
            llm = get_llm(temperature=0.1, max_tokens=128)
            prompt = f"""
Classify this software issue into exactly ONE category: bug, feature, or question.
- bug: broken behavior, crash, error, or defect.
- feature: request for new capability or enhancement.
- question: request for help, guidance, or documentation.

Title: {self.state.title}
Body: {self.state.body}

Return ONLY valid JSON:
{{
  "issue_type": "bug",
  "reason": "Brief reason"
}}
"""
            try:
                raw = str(llm.call(prompt)).strip().replace("```json", "").replace("```", "").strip()
                data = json.loads(raw)
                cat = str(data.get("issue_type", "question")).lower().strip()
                if cat in ("bug", "feature", "question"):
                    self.state.issue_type = cat
                else:
                    self.state.issue_type = "question"
                self.state.reason = str(data.get("reason", "Standard classification"))
            except Exception as e:
                if is_upstream_api_error(e):
                    raise
                self.state.issue_type = "question"
                self.state.reason = "Defaulted to question following parsing check."

        @router(classify_issue)
        def route_type(self):
            return self.state.issue_type

        @listen("bug")
        def bug_crew(self):
            llm = get_llm(temperature=0.1, max_tokens=1536)
            agent = Agent(
                role="Bug Triage Specialist",
                goal="Assess defect severity and outline reproduction steps.",
                backstory="You analyze software bugs, assign severity ratings, and isolate reproduction criteria.",
                llm=llm,
                max_iter=2,
                max_retry_limit=0,
                verbose=False,
            )
            task = Task(
                description=f"Analyze bug '{self.state.title}':\n{self.state.body}\nProvide: 1. Severity, 2. Steps to reproduce, 3. Expected vs Actual behavior, 4. Missing info.",
                expected_output="A structured bug triage report.",
                agent=agent,
            )
            self.state.analysis = str(Crew(agents=[agent], tasks=[task], max_rpm=10, verbose=False).kickoff()).strip()

        @listen("feature")
        def feature_crew(self):
            llm = get_llm(temperature=0.1, max_tokens=1536)
            agent = Agent(
                role="Product Analyst",
                goal="Convert feature requests into structured user stories with acceptance criteria.",
                backstory="You define user needs and acceptance tests for product engineering teams.",
                llm=llm,
                max_iter=2,
                max_retry_limit=0,
                verbose=False,
            )
            task = Task(
                description=f"Convert feature '{self.state.title}' into user story format (As a..., I want..., so that...) with acceptance criteria:\n{self.state.body}",
                expected_output="A user story with acceptance criteria.",
                agent=agent,
            )
            self.state.analysis = str(Crew(agents=[agent], tasks=[task], max_rpm=10, verbose=False).kickoff()).strip()

        @listen("question")
        def question_crew(self):
            llm = get_llm(temperature=0.1, max_tokens=1536)
            agent = Agent(
                role="Developer Support Engineer",
                goal="Provide a concise, helpful answer to technical queries.",
                backstory="You guide developers on proper system configuration and API usage.",
                llm=llm,
                max_iter=2,
                max_retry_limit=0,
                verbose=False,
            )
            task = Task(
                description=f"Draft a helpful response to this query '{self.state.title}':\n{self.state.body}",
                expected_output="A clear technical support response.",
                agent=agent,
            )
            self.state.analysis = str(Crew(agents=[agent], tasks=[task], max_rpm=10, verbose=False).kickoff()).strip()

        @listen(or_(bug_crew, feature_crew, question_crew))
        def finish_triage(self):
            pass

    flow = BugTriageFlow(issue_title=title, issue_body=body)
    await asyncio.to_thread(flow.kickoff)

    return (
        f"# Issue Triage: {flow.state.title}\n\n"
        f"- Classification: {flow.state.issue_type.upper()}\n"
        f"- Rationale: {flow.state.reason}\n\n"
        f"## Specialist Assessment\n\n{flow.state.analysis}"
    )


# ---------------------------------------------------------------------------
# Agent 8: Content Repurposing Flow (Parallel Fan-Out)
# ---------------------------------------------------------------------------
class RepurposingState(BaseModel):
    article_text: str = ""
    article_points: str = ""
    linkedin_post: str = ""
    twitter_thread: str = ""
    newsletter: str = ""


async def run_agent8_content_repurposing(source_text_or_url: str) -> str:
    from crewai import Agent, Crew, Task
    from crewai.flow.flow import Flow, and_, listen, start

    clean_source = source_text_or_url.strip()
    if not clean_source:
        raise ValueError("Please provide an article text or website URL.")

    # Check for URL input (offloaded from event loop with bounded 15s timeout)
    article_text = clean_source
    if clean_source.startswith(("http://", "https://")):
        scraped = await _prefetch_with_timeout(
            lambda u: _scrape_competitor_site(u, max_chars=6000),
            clean_source,
            "Website scraping",
            15.0,
        )
        if scraped and not scraped.startswith(("Website scraping ", "No textual content")):
            article_text = scraped

    if len(article_text) < 30:
        raise ValueError("Input is too short to extract meaningful content (minimum 30 characters required).")

    class ContentRepurposingFlow(Flow[RepurposingState]):
        def __init__(self, text: str):
            super().__init__()
            self.initial_text = text

        @start()
        def load_source(self):
            self.state.article_text = self.initial_text

        @listen(load_source)
        def extract_insights(self):
            llm = get_llm(temperature=0.3, max_tokens=1024)
            extractor = Agent(
                role="Article Insight Extractor",
                goal="Extract key ideas, arguments, and takeaways from the article.",
                backstory="You extract central ideas from source material without inventing claims.",
                llm=llm,
                max_iter=2,
                max_retry_limit=0,
                verbose=False,
            )
            task = Task(
                description=f"Extract the main argument, supporting evidence, and takeaways from:\n\n{self.state.article_text[:6000]}",
                expected_output="A structured summary of key ideas.",
                agent=extractor,
            )
            self.state.article_points = str(Crew(agents=[extractor], tasks=[task], max_rpm=10, verbose=False).kickoff()).strip()

        @listen(extract_insights)
        def make_linkedin(self):
            llm = get_llm(temperature=0.4, max_tokens=768)
            agent = Agent(
                role="LinkedIn Content Strategist",
                goal="Draft an engaging LinkedIn post of ~150 words.",
                backstory="You write compelling, professional social content with strong hooks and calls to action.",
                llm=llm,
                max_iter=2,
                max_retry_limit=0,
                verbose=False,
            )
            task = Task(
                description=f"Write a 150-word LinkedIn post using these points:\n{self.state.article_points}",
                expected_output="A professional LinkedIn post.",
                agent=agent,
            )
            self.state.linkedin_post = str(Crew(agents=[agent], tasks=[task], max_rpm=10, verbose=False).kickoff()).strip()

        @listen(extract_insights)
        def make_twitter(self):
            llm = get_llm(temperature=0.4, max_tokens=768)
            agent = Agent(
                role="Twitter/X Thread Writer",
                goal="Draft an engaging 5-to-6 tweet thread.",
                backstory="You break down complex ideas into numbered, concise tweets.",
                llm=llm,
                max_iter=2,
                max_retry_limit=0,
                verbose=False,
            )
            task = Task(
                description=f"Write exactly six numbered tweets (1/6 to 6/6) based on:\n{self.state.article_points}",
                expected_output="Six numbered tweets.",
                agent=agent,
            )
            self.state.twitter_thread = str(Crew(agents=[agent], tasks=[task], max_rpm=10, verbose=False).kickoff()).strip()

        @listen(extract_insights)
        def make_newsletter(self):
            llm = get_llm(temperature=0.4, max_tokens=768)
            agent = Agent(
                role="Newsletter Writer",
                goal="Write an email newsletter summary with key bullet points.",
                backstory="You write concise, valuable newsletter overviews for subscribers.",
                llm=llm,
                max_iter=2,
                max_retry_limit=0,
                verbose=False,
            )
            task = Task(
                description=f"Write a short newsletter introduction and three informative bullet points based on:\n{self.state.article_points}",
                expected_output="Newsletter intro and 3 key bullets.",
                agent=agent,
            )
            self.state.newsletter = str(Crew(agents=[agent], tasks=[task], max_rpm=10, verbose=False).kickoff()).strip()

        @listen(and_(make_linkedin, make_twitter, make_newsletter))
        def complete_pack(self):
            pass

    flow = ContentRepurposingFlow(text=article_text)
    await asyncio.to_thread(flow.kickoff)

    return (
        f"# Content Repurposing Pack\n\n"
        f"## 1. LinkedIn Post\n\n{flow.state.linkedin_post}\n\n"
        f"---\n\n"
        f"## 2. Twitter / X Thread\n\n{flow.state.twitter_thread}\n\n"
        f"---\n\n"
        f"## 3. Email Newsletter Digest\n\n{flow.state.newsletter}"
    )


# ---------------------------------------------------------------------------
# Agent 9: Lead Qualification Flow (Web Scraping & HOT/WARM/COLD Scoring)
# ---------------------------------------------------------------------------
class LeadState(BaseModel):
    lead_name: str = ""
    website: str = ""
    website_content: str = ""
    enrichment: str = ""
    category: str = "warm"
    reasoning: str = ""
    action: str = ""
    draft_content: str = ""


async def run_agent9_lead_qualification(input_text: str) -> str:
    from crewai import Agent, Crew, Task
    from crewai.flow.flow import Flow, listen, or_, router, start

    clean_input = input_text.strip()
    if not clean_input:
        raise ValueError("Please provide company name and website URL.")

    # Parse company name and website URL
    url_match = re.search(r"https?://[^\s,;\"']+", clean_input)
    if url_match:
        website = url_match.group(0).rstrip(").,")
        name = clean_input.replace(website, "").strip().strip(":,-( ") or urlparse(website).netloc.split(".")[0].title()
    else:
        # Check domain format (e.g. stripe.com)
        domain_match = re.search(r"\b([a-zA-Z0-9-]+\.[a-zA-Z]{2,})\b", clean_input)
        if domain_match:
            website = f"https://{domain_match.group(0)}"
            name = clean_input.replace(domain_match.group(0), "").strip().strip(":,-( ") or domain_match.group(1).split(".")[0].title()
        else:
            name = clean_input
            website = "https://example.com"

    # Pre-scrape website once asynchronously with a 15s timeout guard
    prefetched_site = await _prefetch_with_timeout(
        lambda u: _scrape_competitor_site(u, max_chars=4000),
        website,
        "Website scraping",
        15.0,
    )
    if prefetched_site.startswith(("Website scraping ", "No textual content")):
        prefetched_site = "Public web scraping unavailable. Evaluated from company domain context."

    class LeadQualificationFlow(Flow[LeadState]):
        def __init__(self, c_name: str, c_url: str, site_text: str):
            super().__init__()
            self.c_name = c_name
            self.c_url = c_url
            self.site_text = site_text

        @start()
        def load_lead(self):
            self.state.lead_name = self.c_name
            self.state.website = self.c_url
            self.state.website_content = self.site_text

        @listen(load_lead)
        def enrich_lead(self):
            llm = get_llm(temperature=0.3, max_tokens=1024)
            analyst = Agent(
                role="Lead Research Analyst",
                goal="Summarize company profile, business model, and target market.",
                backstory="You research B2B companies and produce concise profiles based on available evidence.",
                llm=llm,
                max_iter=2,
                max_retry_limit=0,
                verbose=False,
            )
            task = Task(
                description=f"Analyze {self.state.lead_name} ({self.state.website}):\n\nContent:\n{self.state.website_content}\n\nExtract business model, products, and target audience.",
                expected_output="A concise company profile.",
                agent=analyst,
            )
            self.state.enrichment = str(Crew(agents=[analyst], tasks=[task], max_rpm=10, verbose=False).kickoff()).strip()

        @router(enrich_lead)
        def score_lead(self):
            llm = get_llm(temperature=0.2, max_tokens=64)
            prompt = f"""
Classify this B2B sales lead as exactly HOT, WARM, or COLD.
Lead: {self.state.lead_name} ({self.state.website})
Profile: {self.state.enrichment}

HOT: High potential, strong market alignment, immediate relevance.
WARM: Potential fit, needs further qualification or educational nurture.
COLD: Poor fit or mismatched industry.

Return in this exact format:
CATEGORY: HOT (or WARM or COLD)
REASON: brief explanation
"""
            res = str(llm.call(prompt)).strip().upper()
            self.state.reasoning = res
            if "HOT" in res:
                self.state.category = "hot"
            elif "COLD" in res:
                self.state.category = "cold"
            else:
                self.state.category = "warm"
            return self.state.category

        @listen("hot")
        def hot_outreach(self):
            llm = get_llm(temperature=0.4, max_tokens=1024)
            agent = Agent(
                role="Sales Outreach Specialist",
                goal="Draft a highly personalized B2B outreach email.",
                backstory="You write respectful, value-focused introductory emails tailored to verified company details.",
                llm=llm,
                max_iter=2,
                max_retry_limit=0,
                verbose=False,
            )
            task = Task(
                description=f"Draft a personalized cold outreach email for {self.state.lead_name} referencing their offerings:\n{self.state.enrichment}",
                expected_output="An outreach email with subject line.",
                agent=agent,
            )
            self.state.draft_content = str(Crew(agents=[agent], tasks=[task], max_rpm=10, verbose=False).kickoff()).strip()
            self.state.action = "Personalized Outreach Email Generated"

        @listen("warm")
        def warm_nurture(self):
            llm = get_llm(temperature=0.4, max_tokens=1024)
            agent = Agent(
                role="Lead Nurture Specialist",
                goal="Draft 3 weekly educational nurture tips for this lead.",
                backstory="You design helpful, non-pushy educational content sequences for potential clients.",
                llm=llm,
                max_iter=2,
                max_retry_limit=0,
                verbose=False,
            )
            task = Task(
                description=f"Draft 3 educational nurture tips for {self.state.lead_name} related to their industry:\n{self.state.enrichment}",
                expected_output="Three educational nurture tips.",
                agent=agent,
            )
            self.state.draft_content = str(Crew(agents=[agent], tasks=[task], max_rpm=10, verbose=False).kickoff()).strip()
            self.state.action = "Educational Nurture Sequence Prepared"

        @listen("cold")
        def cold_archive(self):
            self.state.action = "Archived; no outreach recommended."
            self.state.draft_content = "Lead archived due to low relevance. Re-evaluate if company profile changes."

        @listen(or_(hot_outreach, warm_nurture, cold_archive))
        def finish_lead(self):
            pass

    flow = LeadQualificationFlow(c_name=name, c_url=website, site_text=prefetched_site)
    await asyncio.to_thread(flow.kickoff)

    return (
        f"# Lead Qualification Assessment\n\n"
        f"- Company: {flow.state.lead_name}\n"
        f"- Website: {flow.state.website}\n"
        f"- Category: {flow.state.category.upper()}\n"
        f"- Assessment: {flow.state.reasoning}\n"
        f"- Action: {flow.state.action}\n\n"
        f"### Action Plan / Draft\n\n{flow.state.draft_content}"
    )


# ---------------------------------------------------------------------------
# Agent 10: Approval Report Crew (Research & Executive Report Generator)
# ---------------------------------------------------------------------------
async def run_agent10_approval_report(input_text: str) -> str:
    from crewai import Agent, Crew, Process, Task

    clean_input = input_text.strip()
    if not clean_input:
        raise ValueError("Please provide a research topic for the approval report.")

    topic = clean_input
    audience = "Executive Leadership & Technical Decision Makers"
    if "Audience:" in clean_input:
        parts = clean_input.split("Audience:", 1)
        topic = parts[0].replace("Topic:", "").strip()
        audience = parts[1].strip() or audience

    search_data = await _prefetch_with_timeout(
        lambda q: perform_duckduckgo_search(q, max_results=4, timeout=10),
        f"{topic} market analysis recent trends",
        "Web search",
        15.0,
    )
    llm_researcher = get_llm(temperature=0.3, max_tokens=1536)
    llm_writer = get_llm(temperature=0.3, max_tokens=2560)

    researcher = Agent(
        role="Senior Research Analyst",
        goal="Compile verified research notes and data points from public sources.",
        backstory="You gather market facts, verify technical developments, and document source citations.",
        llm=llm_researcher,
        max_iter=3,
        max_retry_limit=0,
        verbose=False,
    )

    writer = Agent(
        role="Executive Report Writer",
        goal="Produce a comprehensive, structured Markdown report ready for stakeholder approval.",
        backstory="You write clear, evidence-based executive reports for leadership teams.",
        llm=llm_writer,
        max_iter=3,
        max_retry_limit=0,
        verbose=False,
    )

    research_task = Task(
        description=f"Research '{topic}' for audience '{audience}'. Available findings:\n{search_data}\nOrganize key facts and cite URLs.",
        expected_output="An organized research brief with citations.",
        agent=researcher,
    )

    report_task = Task(
        description=f"""
Write an executive report on '{topic}' for '{audience}' based on the research brief:
Include:
1. Title and Executive Summary
2. Strategic Background & Context
3. Detailed Findings & Industry Insights
4. Business Impact & Risk Analysis
5. Actionable Recommendations
6. Source References
Format in clean Markdown.
""",
        expected_output="A complete executive Markdown report.",
        agent=writer,
        context=[research_task],
    )

    crew = Crew(
        agents=[researcher, writer],
        tasks=[research_task, report_task],
        process=Process.sequential,
        max_rpm=10,
        verbose=False,
    )

    result = await asyncio.to_thread(crew.kickoff)
    return str(result).strip()


# ---------------------------------------------------------------------------
# General Root & Health Endpoints
# ---------------------------------------------------------------------------
@app.get("/", tags=["Health"])
async def root():
    """Service status and endpoint index."""
    return {
        "status": "online",
        "service": "CrewAI Multi-Agent Suite",
        "endpoints": [f"/agent{i}" for i in range(1, 11)],
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Lightweight deployment health check (does not consume LLM quota)."""
    return {"status": "healthy"}


# ---------------------------------------------------------------------------
# Core 10 Agent POST Endpoints
# ---------------------------------------------------------------------------
async def execute_agent_endpoint(agent_label: str, coro) -> AgentResponse:
    """Execute an agent coroutine with timeout enforcement and safe timing logs."""
    started = time.monotonic()
    try:
        output = await asyncio.wait_for(coro, timeout=AGENT_REQUEST_TIMEOUT_SECONDS)
        logger.info("%s completed in %.2fs", agent_label, time.monotonic() - started)
        return AgentResponse(output=output)
    except Exception as e:
        logger.warning("%s failed after %.2fs (%s)", agent_label, time.monotonic() - started, type(e).__name__)
        raise handle_agent_exception(agent_label, e)


@app.post("/agent1", response_model=AgentResponse, tags=["Agents"])
async def endpoint_agent1(payload: AgentRequest):
    """Agent 1: Blog Post Crew (Sequential research, writing, and editing)."""
    return await execute_agent_endpoint("Agent 1", run_agent1_blog_post(payload.input))


@app.post("/agent2", response_model=AgentResponse, tags=["Agents"])
async def endpoint_agent2(payload: AgentRequest):
    """Agent 2: Competitor Analysis Crew (Pre-fetched sequential scraping, pricing, and SWOT)."""
    return await execute_agent_endpoint("Agent 2", run_agent2_competitor_analysis(payload.input))


@app.post("/agent3", response_model=AgentResponse, tags=["Agents"])
async def endpoint_agent3(payload: AgentRequest):
    """Agent 3: Meeting Notes Crew (Async subtasks + structured action items table)."""
    return await execute_agent_endpoint("Agent 3", run_agent3_meeting_notes(payload.input))


@app.post("/agent4", response_model=AgentResponse, tags=["Agents"])
async def endpoint_agent4(payload: AgentRequest):
    """Agent 4: Data Report Crew (Pandas ground-truth metrics + verified report)."""
    return await execute_agent_endpoint("Agent 4", run_agent4_data_report(payload.input))


@app.post("/agent5", response_model=AgentResponse, tags=["Agents"])
async def endpoint_agent5(payload: AgentRequest):
    """Agent 5: Customer Support Flow (Event-driven ticket classification and routing)."""
    return await execute_agent_endpoint("Agent 5", run_agent5_customer_support(payload.input))


@app.post("/agent6", response_model=AgentResponse, tags=["Agents"])
async def endpoint_agent6(payload: AgentRequest):
    """Agent 6: Resume Screening Flow (Score-based routing to shortlist or rejection)."""
    return await execute_agent_endpoint("Agent 6", run_agent6_resume_screening(payload.input))


@app.post("/agent7", response_model=AgentResponse, tags=["Agents"])
async def endpoint_agent7(payload: AgentRequest):
    """Agent 7: Bug Triage Flow (Category router to Bug, Feature, or Question crews)."""
    return await execute_agent_endpoint("Agent 7", run_agent7_bug_triage(payload.input))


@app.post("/agent8", response_model=AgentResponse, tags=["Agents"])
async def endpoint_agent8(payload: AgentRequest):
    """Agent 8: Content Repurposing Flow (Parallel generation of LinkedIn, Twitter, Newsletter)."""
    return await execute_agent_endpoint("Agent 8", run_agent8_content_repurposing(payload.input))


@app.post("/agent9", response_model=AgentResponse, tags=["Agents"])
async def endpoint_agent9(payload: AgentRequest):
    """Agent 9: Lead Qualification Flow (Scraping, enrichment, HOT/WARM/COLD scoring)."""
    return await execute_agent_endpoint("Agent 9", run_agent9_lead_qualification(payload.input))


@app.post("/agent10", response_model=AgentResponse, tags=["Agents"])
async def endpoint_agent10(payload: AgentRequest):
    """Agent 10: Approval Report Crew (Live research and executive report drafting)."""
    return await execute_agent_endpoint("Agent 10", run_agent10_approval_report(payload.input))


if __name__ == "__main__":
    import uvicorn
    
    # Check if port is already in use before starting
    port = int(os.getenv("PORT", "8000"))
    
    def is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
        """Check if a port is already in use."""
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(0.5)
                return sock.connect_ex((host, port)) == 0
        except Exception:
            return False
    
    if is_port_in_use(port):
        print(f"ERROR: Port {port} is already in use. Stop the existing server or set PORT to another port.")
        import sys
        sys.exit(1)
    
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)

