# AI Code Review Agent

An agent that reviews GitHub pull requests for likely bugs and security issues, checks its own findings, and posts comments only after a human approves them.

![Review comment posted by the agent](docs/screenshot_1.png)

## How it works
1. GitHub sends a webhook, and the signature is verified.
2. FastAPI fetches the changed files.
3. LangGraph asks Gemini to find issues, then to verify them.
4. The workflow pauses for human approval.
5. Approved findings are posted as review comments.

## Tech stack
Python, FastAPI, LangGraph, LangChain, Gemini API, GitHub API, pytest

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Fill in `.env`. The GitHub token needs **Pull requests: Read and write**. Add a repository webhook for **Pull requests** events with the same secret.

```powershell
uvicorn app.main:app --reload --port 8000
```

For local testing, forward webhooks in a second terminal:
```powershell
smee.cmd --url YOUR_SMEE_URL --path /webhook --port 8000
```

Approve findings at `http://127.0.0.1:8000/docs`.

## Tests
```powershell
python -m pytest
```

## Current limitations
- Pending reviews are kept in memory and are lost on restart.
- Only the changed lines and nearby context are reviewed.
- At most 10 files per pull request are reviewed.
- Accuracy has not been measured yet.