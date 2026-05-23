# RAG-Powered Technical Documentation Assistant

## Overview

This project is a RAG (Retrieval-Augmented Generation) based technical documentation assistant built using LangGraph, FastAPI, ChromaDB, and Groq LLM.

The assistant retrieves relevant document chunks from technical PDFs and generates grounded answers with references.

---

## Features

- Query Analysis
- Document Retrieval using ChromaDB
- Document Grading
- Answer Generation using Groq LLM
- FastAPI Integration
- PDF Document Ingestion
- Vector Embeddings using HuggingFace

---

## Tech Stack

- Python
- LangGraph
- FastAPI
- ChromaDB
- HuggingFace Embeddings
- Groq API

---

## Project Structure

```bash
app/
│
├── api.py
├── graph.py
├── retriever.py
├── ingest.py
├── main.py
├── state.py

docs/
│
└── Deep+Learning+Ian+Goodfellow.pdf

vectorstore/

README.md
requirements.txt