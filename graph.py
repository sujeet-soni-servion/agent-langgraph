"""LangGraph workflow: intake -> retrieve -> draft -> validate -> (done | retry | fallback).

State flows through nodes; conditional edges decide what runs next:
  retrieve --(no docs)--------------> no_answer -> END
  validate --(passed)---------------> END
  validate --(failed, retries left)-> retrieve   (query is refined using the validator's feedback)
  validate --(failed, no retries)---> fallback -> END
"""
import json
import operator
import re
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

MAX_RETRIES = 2          # extra attempts after the first draft
NO_ANSWER = "I couldn't find this in the provided documents."


# ---------- State: shared data every node reads/writes ----------
class State(TypedDict, total=False):
    question: str
    goal: str
    search_query: str
    docs: list[dict]                       # retrieved chunks
    draft: str
    verdict: dict                          # {faithful, complete, relevant, feedback}
    feedback: str                          # validator feedback fed into the next retrieve/draft
    attempts: int
    status: str                            # passed | max_retries | no_answer
    answer: str
    trace: Annotated[list, operator.add]   # reducer: node outputs are appended, not overwritten


def _json(text: str, default: dict) -> dict:
    try:
        return json.loads(re.search(r"\{.*\}", text, re.S).group(0))
    except Exception:
        return default


def build_graph(store, model, k: int = 4):
    """store = LangChain Chroma vector store, model = LangChain chat model."""

    # ---------- Nodes ----------
    def intake(state: State):
        """Understand the user requirement: goal + a good search query."""
        out = model.invoke(
            'Reply ONLY JSON {"goal": str, "search_query": str}. goal = what the user wants; '
            "search_query = short keyword query for a document search.\nREQUEST: " + state["question"]).content
        j = _json(out, {})
        return {"goal": j.get("goal") or state["question"],
                "search_query": j.get("search_query") or state["question"], "attempts": 0,
                "trace": [{"node": "intake", "goal": j.get("goal"), "search_query": j.get("search_query")}]}

    def retrieve(state: State):
        """Semantic search. On a retry the validator feedback is appended to the query."""
        query = state["search_query"] + (" " + state["feedback"] if state.get("feedback") else "")
        hits = store.similarity_search(query, k=k)
        docs = [{"text": d.page_content, "source": d.metadata.get("source"), "page": d.metadata.get("page")} for d in hits]
        return {"docs": docs, "trace": [{"node": "retrieve", "query": query, "found": len(docs)}]}

    def draft(state: State):
        """Generate an answer grounded only in the retrieved context."""
        ctx = "\n\n".join(f"[{i}] ({d['source']}, page {d['page']}) {d['text']}" for i, d in enumerate(state["docs"], 1))
        fix = f"\nA reviewer rejected your previous draft: {state['feedback']}\nFix this." if state.get("feedback") else ""
        text = model.invoke(
            "Answer the question using ONLY the numbered context. Cite sources like [1]. Be complete and direct. "
            f"If the context lacks the answer reply exactly NO_ANSWER.{fix}\n\nCONTEXT:\n{ctx}\n\n"
            f"QUESTION: {state['question']}").content
        return {"draft": text, "trace": [{"node": "draft", "attempt": state["attempts"] + 1, "draft": text[:300]}]}

    def validate(state: State):
        """LLM-as-judge: accuracy (faithful), completeness, relevance."""
        ctx = "\n".join(d["text"] for d in state["docs"])
        out = model.invoke(
            'You are a strict reviewer. Reply ONLY JSON {"faithful": bool, "complete": bool, "relevant": bool, "feedback": str}.\n'
            "faithful = every claim is supported by CONTEXT. complete = fully answers QUESTION. relevant = on topic. "
            "feedback = one short sentence on what to fix (empty if all true).\n"
            f"QUESTION: {state['question']}\nCONTEXT:\n{ctx}\nANSWER:\n{state['draft']}").content
        v = _json(out, {"faithful": False, "complete": False, "relevant": False, "feedback": "validator output unreadable"})
        v = {"faithful": bool(v.get("faithful")), "complete": bool(v.get("complete")),
             "relevant": bool(v.get("relevant")), "feedback": str(v.get("feedback", ""))}
        return {"verdict": v, "attempts": state["attempts"] + 1, "feedback": v["feedback"],
                "trace": [{"node": "validate", "verdict": v}]}

    def finish(state: State):
        return {"status": "passed", "answer": state["draft"]}

    def fallback(state: State):
        """Retries exhausted: return the last draft with an honest caveat."""
        txt = state["draft"]
        if "NO_ANSWER" in txt:
            return {"status": "no_answer", "answer": NO_ANSWER, "trace": [{"node": "fallback", "reason": "model found no answer"}]}
        return {"status": "max_retries", "trace": [{"node": "fallback", "reason": "validation failed after retries"}],
                "answer": f"{txt}\n\n(Note: this answer could not be fully verified: {state.get('feedback') or 'validation failed'})"}

    def no_answer(state: State):
        return {"status": "no_answer", "answer": NO_ANSWER, "trace": [{"node": "no_answer", "reason": "nothing retrieved"}]}

    # ---------- Conditional routing ----------
    def after_retrieve(state: State):
        return "draft" if state["docs"] else "no_answer"

    def after_validate(state: State):
        v = state["verdict"]
        if v["faithful"] and v["complete"] and v["relevant"] and "NO_ANSWER" not in state["draft"]:
            return "finish"
        if "NO_ANSWER" in state["draft"] and state["attempts"] > 0:
            return "fallback"          # retrying retrieval rarely helps when the model says "not in docs"
        return "retrieve" if state["attempts"] <= MAX_RETRIES else "fallback"

    # ---------- Edges ----------
    g = StateGraph(State)
    for name, fn in [("intake", intake), ("retrieve", retrieve), ("draft", draft), ("validate", validate),
                     ("finish", finish), ("fallback", fallback), ("no_answer", no_answer)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_edge("intake", "retrieve")
    g.add_conditional_edges("retrieve", after_retrieve, {"draft": "draft", "no_answer": "no_answer"})
    g.add_edge("draft", "validate")
    g.add_conditional_edges("validate", after_validate, {"finish": "finish", "retrieve": "retrieve", "fallback": "fallback"})
    g.add_edge("finish", END)
    g.add_edge("fallback", END)
    g.add_edge("no_answer", END)
    return g.compile()
