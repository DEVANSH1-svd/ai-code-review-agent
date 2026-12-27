import asyncio
import hmac
import logging
import uuid
from functools import lru_cache

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.security import APIKeyHeader
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langgraph.types import Command
from pydantic import BaseModel, ValidationError

from app import rag
from app.config import Settings, get_settings
from app.github_client import fetch_pr_files, post_review
from app.review import build_graph
from app.security import verify_signature

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("review-agent")

app = FastAPI(title="AI Code Review Agent")

ACTIONS = {"opened", "reopened", "synchronize"}


class Repository(BaseModel):
    full_name: str


class Head(BaseModel):
    sha: str


class PullRequest(BaseModel):
    head: Head
    base: Head | None = None


class PullRequestEvent(BaseModel):
    pull_request: PullRequest
    action: str
    number: int
    repository: Repository


pending: dict[str, list[dict]] = {}  # reviews waiting for approval
admin_header = APIKeyHeader(name="X-Admin-Token")


@lru_cache
def get_graph():
    settings = get_settings()
    llm = ChatGoogleGenerativeAI(
        model=settings.llm_model, api_key=settings.google_api_key.get_secret_value()
    )

    async def post(repo, number, sha, findings):
        token = settings.github_token.get_secret_value()
        await post_review(repo, number, sha, findings, token)

    return build_graph(llm, post)


async def add_context(repo: str, sha: str, token: str, files: list[dict]) -> None:
    """Attach related repository code to each changed file."""
    settings = get_settings()
    password = settings.postgres_password.get_secret_value()
    dsn = f"host=127.0.0.1 port=5433 dbname=review_agent user=agent password={password}"
    embedder = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        api_key=settings.google_api_key.get_secret_value(),
    )
    if not await asyncio.to_thread(rag.is_indexed, dsn, repo, sha):
        chunks = await rag.fetch_chunks(repo, sha, token)
        if not chunks:
            return
        vectors = await embedder.aembed_documents([c for _, c in chunks])
        await asyncio.to_thread(rag.save, dsn, repo, sha, chunks, vectors)
        log.info("Indexed %d code chunk(s)", len(chunks))
    for f in [f for f in files if "patch" in f][:10]:
        vector = await embedder.aembed_query(f["patch"][:3000])
        found = await asyncio.to_thread(rag.search, dsn, repo, sha, vector, f["filename"])
        f["context"] = "\n\n".join(found)
        log.info("Added %d related chunk(s) for %r", len(found), f["filename"])


async def process_pull_request(
    repo: str, number: int, sha: str, token: str, base_sha: str | None = None
) -> None:
    review_id = str(uuid.uuid4())
    try:
        files = await fetch_pr_files(repo, number, token)
        log.info("PR #%d: reviewing %d changed file(s)", number, len(files))
        if base_sha:
            try:
                await add_context(repo, base_sha, token, files)
            except Exception:  # review still works without extra context
                log.exception("RAG failed; reviewing without context")
        result = await get_graph().ainvoke(
            {"repo": repo, "number": number, "sha": sha, "files": files},
            {"configurable": {"thread_id": review_id}},
        )
    except Exception:
        log.exception("Review of PR #%d failed", number)
        return
    if result["findings"]:
        pending[review_id] = result["findings"]
    log.info("PR #%d: %d finding(s) await approval", number, len(result["findings"]))


def require_admin(
    token: str = Depends(admin_header), settings: Settings = Depends(get_settings)
) -> None:
    expected = settings.admin_token.get_secret_value()
    if not expected or not hmac.compare_digest(token.encode(), expected.encode()):
        raise HTTPException(401, "Wrong admin token")


@app.get("/reviews", dependencies=[Depends(require_admin)])
def list_reviews():
    return {
        rid: [{"id": i, **f} for i, f in enumerate(findings)]
        for rid, findings in pending.items()
    }


@app.post("/reviews/{review_id}/approve", dependencies=[Depends(require_admin)])
async def approve(review_id: str, approved_ids: list[int]):
    """Post the chosen findings. Send [] to reject all of them."""
    if pending.pop(review_id, None) is None:  # pop first, so it cannot post twice
        raise HTTPException(404, "No pending review with this id")
    try:
        await get_graph().ainvoke(
            Command(resume=approved_ids), {"configurable": {"thread_id": review_id}}
        )
    except Exception:
        log.exception("Posting failed")
        raise HTTPException(502, "Posting to GitHub failed; see the server log")
    return {"posted": len(set(approved_ids))}


@app.post("/webhook", status_code=202)
async def webhook(
    request: Request,
    background: BackgroundTasks,
    x_github_event: str | None = Header(default=None),
    x_hub_signature_256: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
):
    body = await request.body()
    secret = settings.github_webhook_secret.get_secret_value()
    if not verify_signature(body, secret, x_hub_signature_256):
        raise HTTPException(401, "Invalid signature")

    if x_github_event != "pull_request":
        return {"status": "ignored"}

    try:
        event = PullRequestEvent.model_validate_json(body)
    except ValidationError:
        raise HTTPException(400, "Unexpected payload")

    if event.action not in ACTIONS or event.repository.full_name != settings.allowed_repo:
        return {"status": "ignored"}

    background.add_task(
        process_pull_request,
        settings.allowed_repo,
        event.number,
        event.pull_request.head.sha,
        settings.github_token.get_secret_value(),
        event.pull_request.base.sha if event.pull_request.base else None,
    )
    return {"status": "accepted"}