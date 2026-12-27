"""RAG: index a repository's Python code and find pieces related to a change."""
import ast
import base64

import httpx
import psycopg

from app.github_client import API

MAX_FILES, MAX_CHUNKS, MAX_CHARS = 50, 80, 3000


def chunk_python(path: str, source: str) -> list[str]:
    """One chunk per top-level function or class; the whole file as a fallback."""
    try:
        nodes = ast.parse(source).body
    except (SyntaxError, ValueError):
        nodes = []
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    parts = [ast.get_source_segment(source, n) for n in nodes if isinstance(n, kinds)]
    return [f"# {path}\n{p[:MAX_CHARS]}" for p in (parts or [source]) if p.strip()]


async def fetch_chunks(repo: str, sha: str, token: str) -> list[tuple[str, str]]:
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    async with httpx.AsyncClient(base_url=API, headers=headers, timeout=20) as client:
        tree = await client.get(f"/repos/{repo}/git/trees/{sha}", params={"recursive": 1})
        tree.raise_for_status()
        files = [
            t for t in tree.json()["tree"]
            if t["type"] == "blob" and t["path"].endswith(".py") and t["size"] < 100_000
        ]
        chunks = []
        for item in files[:MAX_FILES]:
            blob = await client.get(f"/repos/{repo}/git/blobs/{item['sha']}")
            blob.raise_for_status()
            source = base64.b64decode(blob.json()["content"]).decode("utf-8", "replace")
            chunks += [(item["path"], c) for c in chunk_python(item["path"], source)]
    return chunks[:MAX_CHUNKS]


def _vector(values: list[float]) -> str:
    return "[" + ",".join(map(str, values)) + "]"


def is_indexed(dsn: str, repo: str, sha: str) -> bool:
    with psycopg.connect(dsn) as db:
        db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        db.execute(
            "CREATE TABLE IF NOT EXISTS chunks "
            "(repo text, sha text, path text, content text, embedding vector)"
        )
        row = db.execute(
            "SELECT 1 FROM chunks WHERE repo = %s AND sha = %s LIMIT 1", (repo, sha)
        ).fetchone()
    return row is not None


def save(dsn: str, repo: str, sha: str, chunks, vectors) -> None:
    with psycopg.connect(dsn) as db:  # one transaction: all rows or none
        db.execute("DELETE FROM chunks WHERE repo = %s", (repo,))
        for (path, content), vector in zip(chunks, vectors):
            db.execute(
                "INSERT INTO chunks VALUES (%s, %s, %s, %s, %s::vector)",
                (repo, sha, path, content, _vector(vector)),
            )


def search(dsn: str, repo: str, sha: str, vector, exclude: str, k: int = 3) -> list[str]:
    with psycopg.connect(dsn) as db:
        rows = db.execute(
            "SELECT content FROM chunks WHERE repo = %s AND sha = %s AND path <> %s "
            "ORDER BY embedding <=> %s::vector LIMIT %s",  # <=> is cosine distance
            (repo, sha, exclude, _vector(vector), k),
        ).fetchall()
    return [r[0] for r in rows]