import os

from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import Chroma


docs = []

# Load PDFs
for file in os.listdir("docs"):

    if file.endswith(".pdf"):

        loader = PyPDFLoader(f"docs/{file}")

        docs.extend(loader.load())


# Split documents
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

split_docs = splitter.split_documents(docs)


# Embedding model
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Store in ChromaDB
vectorstore = Chroma.from_documents(
    documents=split_docs,
    embedding=embedding,
    persist_directory="vectorstore"
)

print("Documents Indexed Successfully")