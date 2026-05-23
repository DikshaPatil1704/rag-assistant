from fastapi import FastAPI
from pydantic import BaseModel

from app.graph import app_graph


app = FastAPI()


class QueryRequest(BaseModel):

    question: str


# ADD THIS
class FeedbackRequest(BaseModel):

    feedback: str
    comment: str = ""


@app.get("/")
def home():

    return {
        "message": "RAG API Running"
    }


# ADD THIS
@app.get("/documents")
def get_documents():

    return {
        "documents": [
            "Deep Learning PDF"
        ]
    }


@app.post("/query")
def query_rag(request: QueryRequest):

    result = app_graph.invoke({

        "question": request.question,

        "retry_count": 0
    })

    return {

        "question": request.question,

        "answer": result["generation"]
    }


# ADD THIS
@app.post("/feedback")
def feedback(data: FeedbackRequest):

    return {
        "message": "Feedback received",
        "feedback": data.feedback,
        "comment": data.comment
    }