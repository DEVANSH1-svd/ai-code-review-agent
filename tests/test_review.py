import asyncio

from langgraph.types import Command

from app.review import Finding, Findings, Verdict, build_graph


class FakeLLM:
    def with_structured_output(self, schema):
        self.schema = schema
        return self

    async def ainvoke(self, prompt):
        if self.schema is Findings:
            return Findings(findings=[
                Finding(path="a.py", line=1, comment="real"),
                Finding(path="a.py", line=2, comment="false alarm"),
                Finding(path="a.py", line=99, comment="outside diff"),
            ])
        return Verdict(real_ids=[0])


def test_nothing_is_posted_before_approval():
    posted = []

    async def post(repo, number, sha, findings):
        posted.extend(findings)

    async def run():
        graph = build_graph(FakeLLM(), post)
        config = {"configurable": {"thread_id": "t"}}
        files = [{"filename": "a.py", "patch": "@@ -0,0 +1,2 @@\n+x = 1\n+y = 2"}]
        state = {"repo": "me/s", "number": 1, "sha": "abc", "files": files}
        result = await graph.ainvoke(state, config)
        assert [f["comment"] for f in result["findings"]] == ["real"]
        assert posted == []
        await graph.ainvoke(Command(resume=[0]), config)

    asyncio.run(run())
    assert [f["comment"] for f in posted] == ["real"]