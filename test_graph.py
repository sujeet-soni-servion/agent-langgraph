"""Offline test of the conditional routing (no Ollama / Chroma needed): python test_graph.py"""
import json
from types import SimpleNamespace
from graph import build_graph


class FakeModel:
    """Returns scripted answers: drafts and verdicts are consumed in order."""
    def __init__(self, drafts, verdicts):
        self.drafts, self.verdicts = list(drafts), list(verdicts)

    def invoke(self, prompt):
        if prompt.startswith("Reply ONLY JSON {\"goal\""):
            return SimpleNamespace(content=json.dumps({"goal": "g", "search_query": "q"}))
        if prompt.startswith("You are a strict reviewer"):
            return SimpleNamespace(content=json.dumps(self.verdicts.pop(0)))
        return SimpleNamespace(content=self.drafts.pop(0))


class FakeStore:
    def __init__(self, found=True):
        self.found, self.queries = found, []

    def similarity_search(self, query, k=4):
        self.queries.append(query)
        return [SimpleNamespace(page_content="Annual leave is 24 days.", metadata={"source": "a.txt", "page": 1})] if self.found else []


OK = {"faithful": True, "complete": True, "relevant": True, "feedback": ""}
BAD = {"faithful": True, "complete": False, "relevant": True, "feedback": "mention carry-over days"}


def run(store, model):
    out = build_graph(store, model).invoke({"question": "How many leave days?", "trace": []})
    return out["status"], out["attempts"], [t["node"] for t in out["trace"]]


# 1) passes first time
assert run(FakeStore(), FakeModel(["24 days [1]"], [OK])) == ("passed", 1, ["intake", "retrieve", "draft", "validate"])
# 2) fails once, retry (retrieve again with feedback) then passes
s = FakeStore()
assert run(s, FakeModel(["24 days", "24 days, carry over 5 [1]"], [BAD, OK])) == \
    ("passed", 2, ["intake", "retrieve", "draft", "validate", "retrieve", "draft", "validate"])
assert "mention carry-over days" in s.queries[1]          # query refined with validator feedback
# 3) keeps failing -> fallback after retries
st, n, _ = run(FakeStore(), FakeModel(["a", "b", "c"], [BAD, BAD, BAD]))
assert (st, n) == ("max_retries", 3)
# 4) nothing retrieved -> no_answer, draft never runs
assert run(FakeStore(found=False), FakeModel([], [])) == ("no_answer", 0, ["intake", "retrieve", "no_answer"])
# 5) model says NO_ANSWER -> fallback without pointless retries
assert run(FakeStore(), FakeModel(["NO_ANSWER"], [BAD])) == ("no_answer", 1, ["intake", "retrieve", "draft", "validate", "fallback"])
print("all routing tests passed")
