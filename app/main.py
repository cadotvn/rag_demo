from fastapi import FastAPI
from pydantic import BaseModel
from app.rag_pipeline import process_and_index_document, generate_answer_with_context

app = FastAPI(title="Mini RAG Demo with FastAPI")

class IndexRequest(BaseModel):
    text: str

class QueryRequest(BaseModel):
    question: str

@app.post("/index")
def index_document(request: IndexRequest):
    number_of_chunks = process_and_index_document(request.text)
    return {"message": f"Indexed {number_of_chunks} chunks"}

@app.post("/query")
def query_document(request: QueryRequest):
    return generate_answer_with_context(request.question)
