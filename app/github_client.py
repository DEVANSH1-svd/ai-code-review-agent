import httpx

API = "https://api.github.com"


async def fetch_pr_files(
    repo: str, number: int, token: str, transport: httpx.AsyncBaseTransport | None = None
) -> list[dict]:
    """Return every changed file in a pull request, following pagination."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2026-03-10",
    }
    files: list[dict] = []
    async with httpx.AsyncClient(
        base_url=API, headers=headers, timeout=20, transport=transport
    ) as client:
        page = 1
        while True:
            response = await client.get(
                f"/repos/{repo}/pulls/{number}/files",
                params={"per_page": 100, "page": page},
            )
            response.raise_for_status()
            batch = response.json()
            files.extend(batch)
            if len(batch) < 100:
                return files
            page += 1


async def post_review(
    repo: str, number: int, sha: str, findings: list[dict], token: str
) -> None:
    """Post approved findings as one review with inline comments."""
    async with httpx.AsyncClient(base_url=API, timeout=20) as client:
        response = await client.post(
            f"/repos/{repo}/pulls/{number}/reviews",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2026-03-10",
            },
            json={
                "commit_id": sha,
                "event": "COMMENT",
                "body": "AI-assisted review, approved by a human.",
                "comments": [
                    {"path": f["path"], "line": f["line"], "side": "RIGHT", "body": f["comment"]}
                    for f in findings
                ],
            },
        )
        response.raise_for_status()