"""Measure the reviewer on small changes with known bugs (RAG is not included)."""
import asyncio
import json
import time

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import get_settings
from app.review import build_graph

# (name, code, bug line). A bug line of None means the code is meant to be clean.
CASES = [
    ("sql_injection", "def find(db, name):\n    return db.execute(\"SELECT * FROM u WHERE n='\" + name + \"'\")", 2),
    ("empty_list", "def average(items):\n    return sum(items) / len(items)", 2),
    ("shell_injection", "import os\ndef ping(host):\n    os.system('ping ' + host)", 3),
    ("mutable_default", "def add(item, bag=[]):\n    bag.append(item)\n    return bag", 1),
    ("off_by_one", "def last(items):\n    return items[len(items)]", 2),
    ("hardcoded_key", "import requests\nAPI_KEY = 'sk-live-9f8a7b6c5d4e'\n", 2),
    ("eval_input", "def calc(user_text):\n    return eval(user_text)", 2),
    ("clean_add", "def add(a: int, b: int) -> int:\n    return a + b", None),
    ("clean_sql", "def find(db, name):\n    return db.execute('SELECT * FROM u WHERE n = %s', (name,))", None),
    ("clean_average", "def average(items):\n    if not items:\n        return 0\n    return sum(items) / len(items)", None),
]


def make_file(name: str, code: str) -> dict:
    lines = code.rstrip("\n").split("\n")
    patch = f"@@ -0,0 +1,{len(lines)} @@\n" + "\n".join("+" + x for x in lines)
    return {"filename": f"{name}.py", "patch": patch}


def score(bug_line, findings) -> tuple[bool, int]:
    """Return (bug caught, number of findings that are not the known bug)."""
    hits = [f for f in findings if f["line"] == bug_line]
    return bool(hits), len(findings) - len(hits)


async def evaluate(llm, pause: float = 10) -> dict:
    async def never_post(*args):
        raise RuntimeError("evaluation must not post")

    graph = build_graph(llm, never_post)
    usage = UsageMetadataCallbackHandler()
    results = []
    for number, (name, code, bug_line) in enumerate(CASES):
        state = {"repo": "eval", "number": number, "sha": "x", "files": [make_file(name, code)]}
        config = {"configurable": {"thread_id": name}, "callbacks": [usage]}
        start = time.perf_counter()
        try:
            findings = (await graph.ainvoke(state, config))["findings"]
        except Exception as error:
            print(f"{name}: ERROR {type(error).__name__}")
            continue
        seconds = time.perf_counter() - start
        caught, false_alarms = score(bug_line, findings)
        results.append({"name": name, "has_bug": bug_line is not None, "caught": caught,
                        "false_alarms": false_alarms, "seconds": round(seconds, 2),
                        "findings": findings})
        print(f"{name}: caught={caught} false_alarms={false_alarms} {seconds:.1f}s")
        for f in findings:
            print(f"    line {f['line']}: {f['comment']}")
        await asyncio.sleep(pause)  # stay under free-tier rate limits

    tokens = {k: sum(m[k] for m in usage.usage_metadata.values())
              for k in ("input_tokens", "output_tokens")}
    done = len(results)
    return {
        "cases_completed": f"{done}/{len(CASES)}",
        "bugs_caught": f"{sum(r['caught'] for r in results)}/{sum(r['has_bug'] for r in results)}",
        "false_alarms": sum(r["false_alarms"] for r in results),
        "average_seconds": round(sum(r["seconds"] for r in results) / done, 2) if done else None,
        **tokens,
        "results": results,
    }


async def main():
    settings = get_settings()
    llm = ChatGoogleGenerativeAI(
        model=settings.llm_model, api_key=settings.google_api_key.get_secret_value()
    )
    report = await evaluate(llm)
    report["model"] = settings.llm_model
    with open("eval/results.json", "w") as out:
        json.dump(report, out, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())