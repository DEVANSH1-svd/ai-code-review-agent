# AI Code Review Agent

Reviews GitHub pull requests and posts comments only after human approval.

## Status
Stage 1: verified webhook that fetches a pull request's changed files.

## Run
    python -m venv .venv
    # activate the environment, then:
    pip install -r requirements.txt
    copy .env.example to .env and fill it in
    uvicorn app.main:app --reload --port 8000

## Test
    pytest
