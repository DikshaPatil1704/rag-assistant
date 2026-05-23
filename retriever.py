from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import Chroma


embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


vectorstore = Chroma(
    persist_directory="vectorstore",
    embedding_function=embedding
)


retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)


query = input("Ask Question: ")


docs = retriever.invoke(query)


for i, doc in enumerate(docs):

    print("\n")
    print(f"Document {i+1}")
    print(doc.page_content)