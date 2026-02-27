import streamlit as st
from typing import List
from transformers import AutoTokenizer, AutoModel
from xml.etree import ElementTree as ETstrea
import faiss
import openai
from openai import AzureOpenAI
import numpy as np
import os
import json
import torch  # Required for inference even on CPU

# Azure OpenAI Setup
client = AzureOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version="2024-05-01-preview",
)

# Load JSONL (not XML)
@st.cache_data
def extract_abstracts(jsonl_file: str) -> List[dict]:
    articles = []
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            title = item.get("title")
            abstract = item.get("abstract")
            if title and abstract:
                articles.append({"title": title, "abstract": abstract})
    return articles[:300]

data =extract_abstracts("D:/healthcare_rag/healthcare_rag/med-qa-spark-main (1)/med-qa-spark-main (1)/med-qa-spark-main/pubmed_chunk_0.jsonl")

abstracts = [item["abstract"] for item in data]
doc_titles = [item["title"] for item in data]

# BioBERT setup
@st.cache_resource
def load_biobert():
    tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-base-cased-v1.1")
    model = AutoModel.from_pretrained("dmis-lab/biobert-base-cased-v1.1")
    return tokenizer, model

tokenizer, model = load_biobert()

def encode(texts, max_length=512, batch_size=16):
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        tokens = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        with torch.no_grad():
            output = model(**tokens)
        embeddings = output.last_hidden_state.mean(dim=1)
        all_embeddings.append(embeddings.numpy())
    return np.vstack(all_embeddings)

# FAISS Index
@st.cache_resource
def create_faiss_index(abstracts):
    vectors = encode(abstracts)
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    return index, vectors

faiss_index, _ = create_faiss_index(abstracts)

# Retrievers
class BioBERTRetriever:
    def __init__(self, index, corpus, encoder):
        self.index = index
        self.corpus = corpus
        self.encoder = encoder

    def retrieve(self, query, top_k=5):
        q_vec = self.encoder([query])
        _, indices = self.index.search(q_vec, top_k)
        return [self.corpus[i] for i in indices[0]]

class BM25Retriever:
    def retrieve(self, query, top_k=5):
        return [f"BM25 mock document about: {query} #{i+1}" for i in range(top_k)]

class HybridRetriever:
    def __init__(self, bm25_top_k=3, bio_top_k=3):
        self.bm25 = BM25Retriever()
        self.bio = BioBERTRetriever(faiss_index, abstracts, encode)
        self.bm25_top_k = bm25_top_k
        self.bio_top_k = bio_top_k

    def retrieve(self, query, top_k=5):
        bm25_results = self.bm25.retrieve(query, self.bm25_top_k)
        bio_results = self.bio.retrieve(query, self.bio_top_k)
        combined = bm25_results + bio_results
        unique = list(dict.fromkeys(combined))
        return unique[:top_k]

def generate_answer(query, context_docs):
    context = "\n\n".join(context_docs)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "You are a biomedical expert assistant. Provide accurate, evidence-based answers to medical questions based on the provided context."
            },
            {
                "role": "user",
                "content": f"Question: {query}\n\nContext from medical literature:\n{context}\n\nPlease provide a comprehensive answer based on the context provided."
            }
        ],
        temperature=0.2,
        max_tokens=1000
    )
    return response.choices[0].message.content

# Main pipeline
class MedicalQAPipeline:
    def __init__(self, retrieval_method="hybrid"):
        self.retrieval_method = retrieval_method
        self.bm25_retriever = BM25Retriever()
        self.biobert_retriever = BioBERTRetriever(faiss_index, abstracts, encode)
        self.hybrid_retriever = HybridRetriever()

    def get_retriever(self):
        if self.retrieval_method == "bm25":
            return self.bm25_retriever
        elif self.retrieval_method == "biobert":
            return self.biobert_retriever
        else:
            return self.hybrid_retriever

    def answer_question(self, query, top_k=5):
        retriever = self.get_retriever()
        retrieved_docs = retriever.retrieve(query, top_k)
        answer = generate_answer(query, retrieved_docs)
        return {
            "query": query,
            "answer": answer,
            "retrieved_docs": retrieved_docs,
            "method": self.retrieval_method
        }

# === Streamlit UI ===

st.set_page_config(page_title="Medical QA RAG", layout="centered")
st.title("🩺 Medical Question Answering System")
st.markdown("Ask biomedical questions and receive expert answers powered by **BioBERT + GPT**.")

query = st.text_input("🔍 Enter your medical question", value="", placeholder="e.g., What are the treatments for type 2 diabetes?")
method = st.selectbox("Choose retrieval method", ["bm25", "biobert", "hybrid"])

if st.button("Get Answer") and query.strip():
    with st.spinner("🔎 Retrieving relevant documents and generating answer..."):
        pipeline = MedicalQAPipeline(retrieval_method=method)
        result = pipeline.answer_question(query)

        st.subheader("💡 Answer")
        st.markdown(result['answer'])

        st.subheader("📄 Retrieved Documents")
        for i, doc in enumerate(result['retrieved_docs'], 1):
            st.markdown(f"**{i}.** {doc}")

# Footer
st.markdown("---")
st.markdown("Built with 💙 using Streamlit, BioBERT, FAISS, and Azure OpenAI")
