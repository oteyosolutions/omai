# OMAI: Oteyo Multi-Agent Intelligence

A model-independent platform where specialised AI agents work together.

## How it works

An Orchestrator sends simple messages to one assistant. Complex tasks go
through Research, Analysis, Critic, revised Analysis and Report. A Memory
Agent recalls related earlier tasks.

## Setup (Windows)

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file:

```env
LLM_PROVIDER=mock
LLM_API_KEY=
LLM_BASE_URL=
LLM_MODEL=mock-model
LLM_TIMEOUT=60
SEARCH_PROVIDER=none
TAVILY_API_KEY=
```

## Run

```cmd
python -m pytest -v
python -m uvicorn backend.main:create_app --factory --reload
```

Open http://127.0.0.1:8000/dashboard

## Current limits

- No authentication, so run it locally only.
- Memory matches by keyword and may recall outdated results.
- Model output and citations need checking."# omai" 
