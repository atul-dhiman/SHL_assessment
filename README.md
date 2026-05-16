# SHL Assessment Recommender

Conversational agent that recommends SHL assessments from the official product catalog.

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set environment variables
```bash
cp .env.example .env
# Edit .env — add GROQ_API_KEY and/or GEMINI_API_KEY
```
Get keys free:
- Groq: https://console.groq.com (fast, recommended)
- Gemini: https://aistudio.google.com

### 3. Generate catalog
```bash
python scripts/scrape_catalog.py --use-fallback
# Or try live scraping:
python scripts/scrape_catalog.py
```

### 4. Build indexes (optional — auto-built at startup)
```bash
python scripts/build_index.py
```

### 5. Run server
```bash
uvicorn app.main:app --reload --port 8000
```

### 6. Test
```bash
# Health check
curl http://localhost:8000/health

# Chat
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "I need to hire a mid-level Java developer"}]}'

# Run test suite
pytest tests/ -v
```

## API Reference

### GET /health
```json
{"status": "ok"}
```

### POST /chat
**Request:**
```json
{
  "messages": [
    {"role": "user", "content": "Hiring a Java developer who works with stakeholders"},
    {"role": "assistant", "content": "What seniority level?"},
    {"role": "user", "content": "Mid-level, around 4 years"}
  ]
}
```
**Response:**
```json
{
  "reply": "Here are 5 assessments that fit a mid-level Java developer...",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/...", "test_type": "K"},
    {"name": "OPQ32r", "url": "https://www.shl.com/...", "test_type": "P"}
  ],
  "end_of_conversation": false
}
```

## Deploy to Railway

```bash
npm install -g @railway/cli
railway login
railway init
railway up
# Set env vars in Railway dashboard
```

## Deploy to Render

1. Push to GitHub
2. Connect repo in Render dashboard
3. Use `render.yaml` config
4. Set GROQ_API_KEY and GEMINI_API_KEY in env vars

## Architecture

```
User Query
    ↓
Guardrails (classify intent)
    ↓
┌──────────────────────────────┐
│ vague    → ask clarification │
│ off-topic → refuse           │
│ injection → refuse           │
│ comparison → compare         │
│ refinement → update list     │
│ ok        → recommend        │
└──────────────────────────────┘
    ↓
Hybrid Retriever (FAISS + BM25)
    ↓
LLM (Groq / Gemini) — grounded
    ↓
Validator (schema + URL check)
    ↓
ChatResponse
```

## Stack
- FastAPI + Uvicorn
- sentence-transformers (all-MiniLM-L6-v2)
- FAISS (vector search)
- BM25 (keyword search)
- Groq llama-3.3-70b-versatile (primary LLM)
- Google Gemini 1.5 Flash (fallback LLM)
