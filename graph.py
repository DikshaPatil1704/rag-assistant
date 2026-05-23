from dotenv import load_dotenv
load_dotenv()

from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from app.state import GraphState
from app.retriever import retriever


llm = ChatGroq(
    api_key="YOUR API KEY",
    model="llama-3.3-70b-versatile"
)


# Retrieve documents
def retrieve(state):

    docs = retriever.invoke(state["question"])

    return {
        "documents": docs
    }


# Grade documents
def grade_documents(state):

    question = state["question"]

    filtered_docs = []

    for doc in state["documents"]:

        prompt = f"""
        Question:
        {question}

        Document:
        {doc.page_content}

        Is this document relevant to the question?

        Answer only yes or no.
        """

        response = llm.invoke(prompt)

        grade = response.content.lower()

        if "yes" in grade:

            filtered_docs.append(doc)

    return {
        "documents": filtered_docs
    }


# Rewrite query
def rewrite_query(state):

    question = state["question"]

    prompt = f"""
    Rewrite this query to improve document retrieval:

    {question}
    """

    response = llm.invoke(prompt)

    return {
        "question": response.content,
        "retry_count": state["retry_count"] + 1
    }


# Generate answer
def generate(state):

    if len(state["documents"]) == 0:

        return {
            "generation": "I could not find relevant information."
        }

    context = "\n\n".join(
        [doc.page_content for doc in state["documents"]]
    )

    sources = "\n".join(
        [f"Document {i+1}" for i, doc in enumerate(state["documents"])]
    )

    prompt = f"""
    Answer the question using the context below.

    Context:
    {context}

    Question:
    {state['question']}

    Also provide concise answer with citations.
    """

    response = llm.invoke(prompt)

    final_answer = f"""
{response.content}

Sources:
{sources}
"""

    return {
        "generation": final_answer
    }


# Decide next step
def decide_next_step(state):

    if len(state["documents"]) == 0:

        if state["retry_count"] >= 1:

            return "generate"

        return "rewrite_query"

    return "generate"


workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve)

workflow.add_node("grade_documents", grade_documents)

workflow.add_node("rewrite_query", rewrite_query)

workflow.add_node("generate", generate)


workflow.set_entry_point("retrieve")


workflow.add_edge("retrieve", "grade_documents")


workflow.add_conditional_edges(
    "grade_documents",
    decide_next_step,
    {
        "generate": "generate",
        "rewrite_query": "rewrite_query"
    }
)


workflow.add_edge("rewrite_query", "retrieve")

workflow.add_edge("generate", END)


app_graph = workflow.compile()