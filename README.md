# CrewAI Multi-Agent Suite — FastAPI Backend

A production-ready FastAPI backend exposing 10 specialized CrewAI and Flow multi-agent systems through standardized REST API endpoints. Built for university/college assignment submission and cloud deployment.

---

## 1. Project Overview

This repository unifies 10 autonomous AI agent workflows into a clean, single-service FastAPI architecture. Each agent addresses a specific operational domain ranging from automated research and competitive intelligence to code triage, data analysis, and multi-channel content generation.

### Key Features
- **10 Autonomous Agent Endpoints**: Access 10 specialized multi-agent systems via `POST /agent1` to `POST /agent10`.
- **Standardized API Contract**: Every endpoint accepts `{"input": "..."}` and returns `{"output": "..."}` validated using Pydantic models.
- **Asynchronous Execution**: Synchronous CrewAI and Flow executions are offloaded to background worker threads via `asyncio.to_thread` to ensure zero blocking on the FastAPI event loop.
- **Zero Hallucination Grounding**: Deterministic analytical tools (e.g. Pandas ground-truth metrics, live DuckDuckGo web scraping) anchor LLM responses to verified data.
- **Render Ready**: Fully configured for Python 3.11.8 deployment on Render with automatic port binding and health check routes.

---

## 2. Architecture & Agents

| Endpoint | Agent System | Architecture & Workflow | Domain / Responsibility |
|---|---|---|---|
| `POST /agent1` | **Blog Post Crew** | Sequential Crew (Researcher → Writer → Editor) | Autonomous web research, fact synthesis, and 600-word Markdown blog writing. |
| `POST /agent2` | **Competitor Analysis Crew** | Pre-Fetched Sequential Crew (Python Scraper/Search + Analyst → Strategist) | Comprehensive competitive intelligence, pricing comparison, and SWOT analysis for 3 competitor URLs. |
| `POST /agent3` | **Meeting Notes Crew** | Parallel Subtasks + Formatter (Summarizer, Action Finder, Decision Logger, Formatter) | Processes raw meeting transcripts into executive summaries, milestone trackers, and action items Markdown tables. |
| `POST /agent4` | **Data Report Crew** | Sequential Crew (Ground Truth Math + Analyst + Writer + Reviewer) | Analyzes sales CSV data, calculates verifiable revenue and regional performance, and generates an audited business report. |
| `POST /agent5` | **Customer Support Flow** | Event-Driven Flow (Categorizer → Router → Billing / Access / Technical Handlers) | Classifies support tickets into billing, account access, or technical categories, assigns priority, and generates resolution steps. |
| `POST /agent6` | **Resume Screening Flow** | Event-Driven Flow (Scorer → Score Router → Shortlist Summary / Rejection Draft) | Evaluates candidate resume text on a 0–10 scale based purely on evidence, routing high scorers to summary and others to polite drafts. |
| `POST /agent7` | **Bug Triage Flow** | Event-Driven Flow (Classifier → Router → Bug / Feature / Question Crews) | Triage software issues into bugs (reproduction & severity), features (user stories & acceptance criteria), or questions (developer guidance). |
| `POST /agent8` | **Content Repurposing Flow** | Parallel Fan-Out Flow (Insight Extractor → LinkedIn + Twitter + Newsletter) | Extracts core ideas from an article or URL and concurrently produces a LinkedIn post, a 6-tweet thread, and an email newsletter. |
| `POST /agent9` | **Lead Qualification Flow** | Event-Driven Flow (Scraper → Research Analyst → HOT/WARM/COLD Router → Outreach / Nurture) | Scrapes company websites, qualifies B2B leads as HOT, WARM, or COLD, and prepares personalized cold outreach emails or educational nurture tips. |
| `POST /agent10` | **Approval Report Crew** | Sequential Research & Executive Report Crew (Researcher → Executive Writer) | Conducts live web research on any topic and synthesizes an executive briefing complete with findings, risks, and source citations. |

---

## 3. Python Version & System Requirements

- **Python Version**: `3.11.8` (recommended and tested for Render)
- **Framework**: FastAPI with Uvicorn ASGI server
- **LLM Engine**: Google Gemini via CrewAI (`gemini/gemini-3.5-flash-lite`)

---

## 4. Installation & Setup

### 1. Clone or Open the Repository
```bash
git clone https://github.com/premjain7/CREWAI-Assignment.git
cd CREWAI-Assignment
```

### 2. Create and Activate a Virtual Environment
```bash
# macOS / Linux
python3.11 -m venv .venv
source .venv/bin/activate

# Windows (Command Prompt)
py -3.11 -m venv .venv
.venv\Scripts\activate

# Windows (PowerShell)
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Required Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 5. Environment Variable Configuration

Create a `.env` file in the project root (never commit `.env` to version control):

```env
# Required: Your Google Gemini API Key from Google AI Studio
GEMINI_API_KEY=your_gemini_api_key_here

# Optional: Override the default Gemini model (default: gemini/gemini-3.5-flash-lite)
GEMINI_MODEL=gemini/gemini-3.5-flash-lite
```

> **Security Notice**: Never hardcode API keys directly in source files. On cloud platforms such as Render, configure `GEMINI_API_KEY` under the service's Environment settings.

---

## 6. Running Locally

Start the local development server:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

The service will start at `http://localhost:8000`.

- **Interactive API Documentation (Swagger UI)**: `http://localhost:8000/docs`
- **Alternative Documentation (ReDoc)**: `http://localhost:8000/redoc`
- **Health Check**: `http://localhost:8000/health`

---

## 7. API Documentation & Examples

All 10 endpoints follow the exact schema:

**Request Header**: `Content-Type: application/json`

```json
{
  "input": "Your input text here"
}
```

**Response Format**: `200 OK`

```json
{
  "output": "Generated result as formatted text"
}
```

---

### Endpoint Reference

#### 1. Blog Post Generator (`POST /agent1`)
- **Input**: Topic of the blog post.
- **Request Example**:
```json
{
  "input": "The Impact of Artificial Intelligence in Healthcare Diagnostics"
}
```

#### 2. Competitor Intelligence (`POST /agent2`)
- **Input**: Exactly three competitor URLs (separated by commas or newlines).
- **Request Example**:
```json
{
  "input": "https://notion.so, https://coda.io, https://evernote.com"
}
```

#### 3. Meeting Minutes & Action Items (`POST /agent3`)
- **Input**: Raw meeting transcript text.
- **Request Example**:
```json
{
  "input": "Alice: Welcome everyone. We need to release the beta by November 20th. Bob: I will finalize the Docker deployment scripts by this Friday. Charlie: I'll test the database migration over the weekend. Alice: Great, agreed. Let's reconvene on Monday."
}
```

#### 4. Sales Data Report (`POST /agent4`)
- **Input**: Raw CSV data text including headers and records.
- **Request Example**:
```json
{
  "input": "Product,Region,Units Sold,Revenue\nAlpha Widget,North,120,6000\nBeta Gadget,South,90,4500\nGamma Device,East,150,7500"
}
```

#### 5. Customer Support Ticket Triage (`POST /agent5`)
- **Input**: Customer support issue or complaint text.
- **Request Example**:
```json
{
  "input": "I was charged $49 twice on my credit card for invoice #1042. Can you please check and process a refund?"
}
```

#### 6. Resume Screening (`POST /agent6`)
- **Input**: Candidate resume text.
- **Request Example**:
```json
{
  "input": "Jane Doe\nSenior Backend Engineer\nSkills: Python, FastAPI, Docker, Kubernetes, PostgreSQL, AWS\nExperience: 6 years building distributed microservices at ScaleCorp. Led migration to containerized workflows.\nEducation: B.S. in Computer Science."
}
```

#### 7. Bug Triage & Classification (`POST /agent7`)
- **Input**: Software issue title and description (on separate lines or unified).
- **Request Example**:
```json
{
  "input": "User checkout fails with 500 internal server error\nWhen users click complete order with a coupon code applied, the API returns a 500 error and the order is not created."
}
```

#### 8. Multi-Channel Content Repurposing (`POST /agent8`)
- **Input**: Article text or public article URL.
- **Request Example**:
```json
{
  "input": "Microservices architecture divides a large application into smaller independent services that communicate over APIs. While it offers superior scalability and fault isolation, teams must manage distributed data consistency, network latency, and operational complexity with container orchestration."
}
```

#### 9. B2B Lead Qualification (`POST /agent9`)
- **Input**: Company name and website URL.
- **Request Example**:
```json
{
  "input": "Stripe, https://stripe.com"
}
```

#### 10. Autonomous Research & Executive Report (`POST /agent10`)
- **Input**: Research topic (and optional audience specification).
- **Request Example**:
```json
{
  "input": "The Impact of Quantum Computing on Modern Cybersecurity Infrastructure"
}
```

---

## 8. Postman Testing Guide

You can easily test the endpoints using Postman or cURL:

### cURL Example (Testing Agent 5 - Customer Support):
```bash
curl -X POST "http://localhost:8000/agent5" \
     -H "Content-Type: application/json" \
     -d '{"input": "I am unable to log in to my account. It says password incorrect even after resetting."}'
```

### Postman Setup Steps:
1. Open Postman and click **New Request**.
2. Set the HTTP method to `POST`.
3. Enter the URL: `http://localhost:8000/agent1` (replace `agent1` with whichever agent you wish to test).
4. Go to the **Headers** tab and add:
   - `Content-Type`: `application/json`
5. Go to the **Body** tab, select **raw**, and set the type to **JSON**.
6. Enter a valid payload:
   ```json
   {
     "input": "Explain the role of containerization in DevOps."
   }
   ```
7. Click **Send** and inspect the `{"output": "..."}` response.

---

## 9. Render Deployment Instructions

This repository is pre-configured for one-click or Git-connected deployment on [Render](https://render.com/).

### Deployment Steps:
1. Push this repository (`CREWAI-Assignment`) to your GitHub account:
   ```bash
   git init
   git add app.py requirements.txt README.md
   git commit -m "Initial submission release"
   git remote add origin https://github.com/<your-username>/CREWAI-Assignment.git
   git branch -M main
   git push -u origin main
   ```
2. Log in to your [Render Dashboard](https://dashboard.render.com/).
3. Click **New +** and select **Web Service**.
4. Connect your GitHub repository (`CREWAI-Assignment`).
5. Configure the following service settings:
   - **Name**: `crewai-assignment`
   - **Environment**: `Python 3`
   - **Region**: Choose the closest region (e.g. `Oregon (US West)` or `Frankfurt (EU)`)
   - **Branch**: `main`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn app:app --host 0.0.0.0 --port $PORT`
6. Under **Environment Variables**, add:
   - `GEMINI_API_KEY`: `[Your Google Gemini API Key]`
   - `GEMINI_MODEL`: `gemini/gemini-3.5-flash-lite` (optional)
   - `AGENT_REQUEST_TIMEOUT`: `90` (recommended for Render's 100s proxy timeout; local default is `120` seconds)
   - `PYTHON_VERSION`: `3.11.8`
7. Click **Create Web Service**.
8. Once deployed, verify your service by navigating to:
   - `https://<your-render-url>.onrender.com/health` (returns `{"status": "healthy"}`)
   - `https://<your-render-url>.onrender.com/docs` (interactive Swagger UI)

---

## 10. Repository Verification

The repository root contains strictly the three required files:

```text
CREWAI-Assignment/
├── app.py
├── requirements.txt
└── README.md
```

No unnecessary virtual environments, `.env` files, temporary artifacts, or cache directories are included.

