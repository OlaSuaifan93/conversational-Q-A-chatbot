# 💬 Lipedema RAG Chatbot

## Overview

This project is a **Retrieval-Augmented Generation (RAG) chatbot** designed to answer questions about lipedema using a medical training guide. It combines **vector search (Pinecone)** with a **local LLM (Ollama - Llama 3)** to generate context-aware, document-grounded responses.

The system is split into two pipelines:

* **Ingestion Pipeline (`ingest.py`)** → builds the vector database
* **Application Pipeline (`app.py`)** → runs the chatbot interface

---

## ⚙️ Architecture

```
PDF Document
    ↓
Text Chunking (LangChain)
    ↓
Embeddings (Ollama - nomic-embed-text)
    ↓
Vector Database (Pinecone)
    ↓
User Query
    ↓
Retriever (Top-K similar chunks)
    ↓
LLM (Llama 3 via Ollama)
    ↓
Answer
```

---

## 📁 Project Structure

```
├── ingest.py                  # Builds vector database (run once)
├── app.py                    # Streamlit chatbot interface
├── lipedemaTrainerGuide.pdf  # Medical knowledge source
├── .env                      # API keys
├── requirements.txt
└── README.md
```

---

## 🚀 Features

* Retrieval-Augmented Generation (RAG)
* PDF document ingestion and processing
* Semantic search using embeddings
* Pinecone vector database storage
* Local LLM inference via Ollama (Llama 3)
* Streamlit interactive chatbot UI
* Domain-specific healthcare assistant (Lipedema)

---

## 🧠 Tech Stack

### Core AI

* Llama 3 (Ollama)
* Nomic Embeddings (Ollama)

### Frameworks

* LangChain
* Streamlit

### Vector Database

* Pinecone

### Document Processing

* PyPDF

---

## 📦 Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/lipedema-rag-chatbot.git
cd lipedema-rag-chatbot
```

---

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
```

---

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Install Ollama models

```bash
ollama pull llama3
ollama pull nomic-embed-text
```

---

### 5. Configure environment variables

Create a `.env` file:

```env
PINECONE_API_KEY=your_pinecone_api_key
```

---

## ⚙️ How to Run

### Step 1 — Build the vector database (IMPORTANT)

Run this **once only**:

```bash
python ingest.py
```

This will:

* Load PDF
* Chunk text
* Generate embeddings
* Store vectors in Pinecone

---

### Step 2 — Run the chatbot

```bash
streamlit run app.py
```

---

## 💬 Example Questions

* What is lipedema?
* What are the stages of lipedema?
* How is lipedema diagnosed?
* What are treatment options?
* How can lifestyle changes help manage symptoms?

---

## ⚠️ Disclaimer

This chatbot is for **educational purposes only** and does not provide medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for medical concerns.

---

## 🔮 Future Improvements

* Add citations (page-level references from PDF)
* Conversational memory
* Hybrid search (keyword + vector)
* Multi-document support
* Authentication system
* Deployment (Streamlit Cloud / AWS)
* Medical safety guardrails

---

## 👨‍💻 Author

**Ola Suaifan**
Graduate Data Science Student
Montclair State University

GitHub: https://github.com/OlaSuaifan93
LinkedIn: https://www.linkedin.com/in/ola-suaifan/
