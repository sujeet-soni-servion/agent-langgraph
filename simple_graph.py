
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

class State(TypedDict):
    text: str
    count: int



def shout(state:State):
    _text = str(state.get("text")).upper()
    _count = state.get("count") + 1
    return {"text": _text, "count": _count}

def excite(state:State):
    _text = state.get("text") + " !!!"
    _count = state.get("count") + 1
    return {"text": _text, "count": _count}

g = StateGraph(State)
g.add_node("shout", shout)
g.add_node("excite", excite)
g.add_edge(START, "shout")
g.add_edge("shout", "excite")
g.add_edge("excite", END)
g.compile()



