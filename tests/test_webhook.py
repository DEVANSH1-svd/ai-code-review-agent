import asyncio
import hashlib
import hmac
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import Settings, get_settings
from app.github_client import fetch_pr_files

SECRET = "test-secret"


@pytest.fixture
def calls(monkeypatch):
    recorded = []

    async def fake_process(repo, number, sha, token, base_sha):
        recorded.append((repo, number))

    monkeypatch.setattr(main, "process_pull_request", fake_process)
    main.app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        github_webhook_secret=SECRET,
        github_token="fake",
        allowed_repo="me/sandbox",
    )
    yield recorded
    main.app.dependency_overrides.clear()


def send(action="opened", repo="me/sandbox", secret=SECRET):
    body = json.dumps(
        {
            "action": action,
            "number": 7,
            "repository": {"full_name": repo},
            "pull_request": {"head": {"sha": "abc"}},
        }
    ).encode()
    signature = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return TestClient(main.app).post(
        "/webhook",
        content=body,
        headers={"X-GitHub-Event": "pull_request", "X-Hub-Signature-256": signature},
    )


def test_valid_event_is_processed(calls):
    assert send().status_code == 202
    assert calls == [("me/sandbox", 7)]


def test_bad_signature_is_rejected(calls):
    assert send(secret="wrong").status_code == 401
    assert calls == []


@pytest.mark.parametrize("kwargs", [{"action": "closed"}, {"repo": "other/repo"}])
def test_irrelevant_event_is_ignored(calls, kwargs):
    assert send(**kwargs).json() == {"status": "ignored"}
    assert calls == []


def test_fetch_follows_pagination():
    def handler(request):
        count = 100 if request.url.params["page"] == "1" else 3
        return httpx.Response(200, json=[{"filename": "a.py"}] * count)

    files = asyncio.run(
        fetch_pr_files("me/sandbox", 7, "fake", transport=httpx.MockTransport(handler))
    )
    assert len(files) == 103