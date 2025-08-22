from fastapi import FastAPI
from .models import ChatRequest, ChatResponse
from .llm import run_chain

app = FastAPI(
    title="Local AI Assistant",
    description="A FastAPI wrapper around LangChain + Qdrant + OpenAI.",
    version="1.0.0"
)

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    response = run_chain(req.message)
    return ChatResponse(response=response)

@app.get("/health")
def health():
    return {"status": "ok"}
