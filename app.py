import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings

from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from langchain.chains import RetrievalQA

# =========================
# Load env
# =========================
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

INDEX_NAME = "lipedema-rag"

# =========================
# Streamlit UI
# =========================
st.set_page_config(page_title="Lipedema Chatbot")
st.title("💬 Lipedema Chatbot")

# =========================
# Embeddings (same as ingest)
# =========================
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# =========================
# Pinecone connection
# =========================
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)

vectorstore = PineconeVectorStore(
    index_name=INDEX_NAME,
    embedding=embeddings
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# =========================
# LLM
# =========================
llm = Ollama(model="llama3", temperature=0.3)

qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"
)

# =========================
# Chat input
# =========================
question = st.text_input("Ask a question about lipedema")

if st.button("Ask") and question:

    with st.spinner("Searching medical knowledge..."):

        response = qa.run(question)

    st.subheader("Answer")
    st.write(response)