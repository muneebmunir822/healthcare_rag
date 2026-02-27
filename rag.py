from transformers import AutoTokenizer, AutoModel
from xml.etree import ElementTree as ET
from typing import List
import torch
import faiss
import openai
import os
import pandas as pd
from openai import AzureOpenAI
import numpy as np
import json


# 🔹 Azure OpenAI Setup
client = AzureOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version="2024-05-01-preview",
)

# 🔹 Parse PubMed XML
def extract_abstracts(jsonl_file: str):
    articles = []
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            title = item.get("title") or item.get("ArticleTitle")
            abstract = item.get("abstract") or item.get("AbstractText")
            if title and abstract:
                articles.append({"title": title, "abstract": abstract})
    return articles

# Load and process data
data = data = extract_abstracts("D:/healthcare_rag/healthcare_rag/med-qa-spark-main (1)/med-qa-spark-main (1)/med-qa-spark-main/pubmed_chunk_0.jsonl")

data = data[:300]  # Limit for testing

# 🔹 BioBERT Embedding
tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-base-cased-v1.1")
model = AutoModel.from_pretrained("dmis-lab/biobert-base-cased-v1.1")

def encode(texts, max_length=512, batch_size=16):
    """Encode texts using BioBERT model (CPU only)."""
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        tokens = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )

        with torch.no_grad():
            output = model(**tokens)
        embeddings = output.last_hidden_state.mean(dim=1)
        all_embeddings.append(embeddings.numpy())

    return np.vstack(all_embeddings)

# 🔹 Encode & Index into FAISS
abstracts = [item["abstract"] for item in data]
doc_titles = [item["title"] for item in data]
abstracts = abstracts[:300]  # Limit for performance
vectors = encode(abstracts, batch_size=16)

faiss_index = faiss.IndexFlatL2(vectors.shape[1])
faiss_index.add(vectors)

# 🔹 FAISS Retriever
class BioBERTRetriever:
    """Retriever using BioBERT embeddings and FAISS index."""
    
    def __init__(self, index, corpus, encoder):
        self.index = index
        self.corpus = corpus  # full abstracts
        self.encoder = encoder

    def retrieve(self, query, top_k=5):
        """Retrieve top-k most similar documents."""
        q_vec = self.encoder([query])
        _, indices = self.index.search(q_vec, top_k)
        return [self.corpus[i] for i in indices[0]]

# 🔹 BM25 Retriever (Mock Implementation)
class BM25Retriever:
    """Mock BM25 retriever - replace with actual BM25 implementation."""
    
    def retrieve(self, query, top_k=5):
        """Mock retrieval - replace with actual BM25 logic."""
        return [f"BM25 mock document about: {query} #{i+1}" for i in range(top_k)]

# 🔹 Hybrid Retriever
class HybridRetriever:
    """Combines BM25 and BioBERT retrieval methods."""
    
    def __init__(self, bm25_top_k=3, bio_top_k=3):
        self.bm25 = BM25Retriever()
        self.bio = BioBERTRetriever(faiss_index, abstracts, encode)
        self.bm25_top_k = bm25_top_k
        self.bio_top_k = bio_top_k

    def retrieve(self, query, top_k=5):
        """Retrieve documents using both BM25 and BioBERT, then combine results."""
        bm25_results = self.bm25.retrieve(query, self.bm25_top_k)
        bio_results = self.bio.retrieve(query, self.bio_top_k)
        combined = bm25_results + bio_results
        # Remove duplicates while preserving order
        unique = list(dict.fromkeys(combined))
        return unique[:top_k]

# 🔹 Answer Generator using Azure OpenAI
def generate_answer(query, context_docs):
    """Generate answer using Azure OpenAI GPT model."""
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

# 🔹 Main RAG Pipeline
class MedicalQAPipeline:
    """Complete medical question answering pipeline."""
    
    def __init__(self, retrieval_method="hybrid"):
        self.retrieval_method = retrieval_method
        self.bm25_retriever = BM25Retriever()
        self.biobert_retriever = BioBERTRetriever(faiss_index, abstracts, encode)
        self.hybrid_retriever = HybridRetriever()
    
    def get_retriever(self):
        """Get the appropriate retriever based on method."""
        if self.retrieval_method == "bm25":
            return self.bm25_retriever
        elif self.retrieval_method == "biobert":
            return self.biobert_retriever
        else:  # hybrid
            return self.hybrid_retriever
    
    def answer_question(self, query, top_k=5):
        """Complete pipeline: retrieve documents and generate answer."""
        retriever = self.get_retriever()
        retrieved_docs = retriever.retrieve(query, top_k)
        answer = generate_answer(query, retrieved_docs)
        
        return {
            "query": query,
            "answer": answer,
            "retrieved_docs": retrieved_docs,
            "method": self.retrieval_method
        }

# 🔹 Example Usage
if __name__ == "__main__":
    # Initialize pipeline
    pipeline = MedicalQAPipeline(retrieval_method="hybrid")
    
    # Example question
    user_question = "What are the treatments for type 2 diabetes?"
    
    # Get answer
    result = pipeline.answer_question(user_question)
    
    print("=== Medical QA System Results ===")
    print(f"\nQuestion: {result['query']}")
    print(f"Method: {result['method']}")
    print(f"\nAnswer:\n{result['answer']}")
    print(f"\nRetrieved Documents:")
    for i, doc in enumerate(result['retrieved_docs'], 1):
        print(f"{i}. {doc[:100]}..." if len(doc) > 100 else f"{i}. {doc}")

# 🔹 API Integration Functions (for future backend integration)
def process_medical_query(query: str, method: str = "hybrid", top_k: int = 5):
    """Function to be called by the web API."""
    pipeline = MedicalQAPipeline(retrieval_method=method)
    return pipeline.answer_question(query, top_k)

def get_available_methods():
    """Return available retrieval methods."""
    return ["bm25", "biobert", "hybrid"]
