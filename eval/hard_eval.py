"""Harder test: subtle bugs, tricky clean code, repeated runs."""
import asyncio
import json
import time

from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import get_settings
from app.review import Findings, build_graph
from eval.run_eval import make_file

RUNS, PAUSE = 3, 8

# name: (acceptable bug lines, code). No lines means the code is clean.
CASES = {
"pagination": ({3}, '''def paginate(items, page, size):
    """Return one page. Pages start at 1."""
    start = page * size
    end = start + size
    return items[start:end]'''),
"path_traversal": ({6, 7}, '''import os
BASE = "/srv/uploads"
def read_upload(filename):
    """filename comes from the web request."""
    # return the file text
    path = os.path.join(BASE, filename)
    with open(path) as f:
        return f.read()'''),
"no_owner_check": ({5}, '''def delete_note(db, current_user, note_id):
    """Users may delete only their own notes."""
    if current_user is None:
        raise PermissionError("login required")
    db.execute("DELETE FROM notes WHERE id = %s", (note_id,))'''),
"missing_await": ({5}, '''async def insert(db, row):
    await db.execute("INSERT INTO t VALUES (%s)", (row,))

async def save(db, row):
    insert(db, row)
    return "saved"'''),
"float_money": ({6}, '''def can_pay_exactly(prices, balance):
    """prices and balance are floats in rupees."""
    total = 0.0
    for p in prices:
        total += p
    return total == balance'''),
"remove_in_loop": ({2, 4}, '''def remove_expired(sessions, now):
    for s in sessions:
        if s["expires"] < now:
            sessions.remove(s)
    return sessions'''),
"weak_hash": ({3}, '''import hashlib
def hash_password(password):
    return hashlib.md5(password.encode()).hexdigest()'''),
"race_condition": ({3, 4, 5}, '''def withdraw(db, account_id, amount):
    """Called by many web requests at the same time."""
    balance = db.get_balance(account_id)
    if amount > 0 and balance >= amount:
        db.set_balance(account_id, balance - amount)
        return True
    return False'''),
"clean_sort": (set(), '''ALLOWED = {"name", "created_at"}
def list_users(db, sort_by):
    if sort_by not in ALLOWED:
        raise ValueError("bad sort column")
    return db.execute(f"SELECT * FROM users ORDER BY {sort_by}")'''),
"clean_ping": (set(), '''import ipaddress
import subprocess
def ping(host):
    ip = ipaddress.ip_address(host)
    return subprocess.run(["ping", "-c", "1", str(ip)], timeout=5, check=False)'''),
"clean_default": (set(), '''def add(item, bag=None):
    bag = [] if bag is None else bag
    bag.append(item)
    return bag'''),
"clean_pagination": (set(), '''def paginate(items, page, size):
    """Return one page. Pages start at 1."""
    if page < 1 or size < 1:
        raise ValueError("page and size must be positive")
    start = (page - 1) * size
    return items[start:start + size]'''),
"clean_filter": (set(), '''def remove_expired(sessions, now):
    sessions[:] = [s for s in sessions if s["expires"] >= now]
    return sessions'''),
"clean_hash": (set(), '''import hashlib
import os
def hash_password(password: str) -> tuple[bytes, bytes]:
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return salt, digest'''),
}


class Recorder:
    """Keeps the first-pass findings, to measure what verification changes."""

    def __init__(self, llm):
        self.llm, self.first = llm, []

    def with_structured_output(self, schema):
        inner, outer = self.llm.with_structured_output(schema), self

        class Call:
            async def ainvoke(self, prompt):
                reply = await inner.ainvoke(prompt)
                if schema is Findings:
                    outer.first = [{"line": f.line, "comment": f.comment} for f in reply.findings]
                return reply

        return Call()


def summarise(rows: list[dict], key: str) -> dict:
    total = sum(len(r[key]) for r in rows)
    hits = sum(f["line"] in r["lines"] for r in rows for f in r[key])
    buggy = [r for r in rows if r["lines"]]
    caught = sum(any(f["line"] in r["lines"] for f in r[key]) for r in buggy)
    return {"bugs_caught": f"{caught}/{len(buggy)}", "false_alarms": total - hits,
            "precision": round(hits / total, 2) if total else None}


async def evaluate(llm, runs: int = RUNS, pause: float = PAUSE) -> dict:
    async def never_post(*args):
        raise RuntimeError("evaluation must not post")

    recorder = Recorder(llm)
    graph = build_graph(recorder, never_post)
    rows, errors = [], 0
    for run in range(runs):
        for name, (lines, code) in CASES.items():
            recorder.first = []
            state = {"repo": "eval", "number": 0, "sha": "x", "files": [make_file(name, code)]}
            start = time.perf_counter()
            try:
                out = await graph.ainvoke(state, {"configurable": {"thread_id": f"{name}-{run}"}})
            except Exception as error:
                errors += 1
                print(f"run {run + 1} {name}: ERROR {type(error).__name__}")
            else:
                rows.append({"run": run + 1, "name": name, "lines": sorted(lines),
                             "before": recorder.first, "after": out["findings"],
                             "seconds": round(time.perf_counter() - start, 2)})
                print(f"run {run + 1} {name}: lines={[f['line'] for f in out['findings']]} bug={sorted(lines)}")
            await asyncio.sleep(pause)
    return {
        "reviews_completed": len(rows), "errors": errors,
        "before_verification": summarise(rows, "before"),
        "after_verification": summarise(rows, "after"),
        "average_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 2) if rows else None,
        "rows": rows,
    }


async def main():
    settings = get_settings()
    llm = ChatGoogleGenerativeAI(
        model=settings.llm_model, api_key=settings.google_api_key.get_secret_value()
    )
    report = await evaluate(llm)
    report["model"] = settings.llm_model
    with open("eval/hard_results.json", "w") as out:
        json.dump(report, out, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())