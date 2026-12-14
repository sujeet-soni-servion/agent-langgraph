

import os
from fastapi import FastAPI, UploadFile, File
from pypdf import PdfReader
from pydantic import BaseModel
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from graph import build_graph


app = FastAPI(title="AI Agent")

store=Chroma(collection_name="document", persist_directory="chroma_db", 
             embedding_function=OllamaEmbeddings(model=os.getenv("EMBED_MODEL", "nomic-embed-text")))
SOURCES=[]

os.makedirs(os.getenv("UPLOAD_DIR", "upload"), exist_ok=True)

def get_model(name:str):
    return ChatOllama(model="llama3.2" if name == "ollama" else name, temperature=0) 

@app.post("/upload")
def upload_docs(file:UploadFile=File(...)):
    file_path=os.path.join("upload", file.filename)
    with open(file_path, "wb") as f:
        f.write(file.file.read())

    return {"message": "file uploaded successfully"}

@app.post("/ingest")
def ingest():
    texts, metas=[], []
    for f in os.listdir("upload"):
        path=os.path.join("upload", f)
        pages=[p.extract_text() for p in PdfReader(path).pages] if f.endswith(".pdf") else [open(path, encoding="utf-8").read()]
        for n, text in enumerate(pages, 1):
            for line in (l.strip() for l in text.splitlines() if l.strip()):
                texts.append(line)
                metas.append({ "page": n, "source": f })
    store.add_texts(texts, metadatas=metas)
    return { "chunks": len(texts) }

@tool
def search_documents(query: str) -> str:
    """Search the company documents (HR policies). Use for any company fact. Input: a short search query."""
    docs = store.similarity_search(query=query, k=3)
    SOURCES.extend(f"{d.metadata['source']} (page {d.metadata['page']})" for d in docs)
    return "\n".join(f"{d.page_content} [{d.metadata["source"]} page {d.metadata["page"]}]" for d in docs) or "No records found"

def make_parse_tool(model):
    @tool
    def parse_requirements(text: str) -> str:
        """Break a complex or vague user request into a goal and sub-questions. Input: the user's text."""
        return model.invoke(f"Extract the goal and a list of sub-questions from this request:\n{text}").content
    return parse_requirements

class AskQuestion(BaseModel):
    question: str
    model: str = "llama3.2"

@app.post("/agent")
def run_agent(req: AskQuestion):
    SOURCES.clear()
    model=get_model(req.model)
    agent=create_agent(model, tools=[make_parse_tool(model), search_documents], 
                       system_prompt="You answer questions about company policy. Use parse_requirements for multi-part "
                                       "requests and search_documents for facts; never guess. Cite sources as (file, page). "
                                       "If the documents don't contain the answer, say so.")
    results=agent.invoke({ "messages": [{ "role": "user", "content": req.question}]})

    traces=[]
    for m in results["messages"]:
        if getattr(m, "tool_calls", None):
            traces += [{ "action": c["name"], "input": c["args"]} for c in m.tool_calls]
        elif m.type == "tool":
            traces[-1]["observation"] = m.content

    answer = results["messages"][-1].content
    if isinstance(answer, list):   # content blocks -> text
        answer = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in answer)
    return {"trace": traces, "answer": answer or "No answer.", "sources": sorted(set(SOURCES))}

@app.post("/workflow")
def run_workflow(req: AskQuestion):
    wf = build_graph(store, get_model(req.model))
    out = wf.invoke({"question": req.question, "trace": []})
    sources = sorted({f"{d['source']} (page {d['page']})" for d in out.get("docs", [])})
    return {"status": out["status"], "attempts": out.get("attempts", 0), "answer": out["answer"],
            "sources": sources, "verdict": out.get("verdict"), "trace": out["trace"]}


@app.get("/workflow/diagram")
def workflow_diagram():
    """Mermaid source of the graph (paste into https://mermaid.live)."""
    return {"mermaid": build_graph(store, get_model("ollama")).get_graph().draw_mermaid()}