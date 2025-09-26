#!/usr/bin/env python3
"""
Simple RAG Demo for Medical Literature Search
This version uses direct Ollama API calls without LangChain dependencies
"""

import requests
import json
import os
from typing import List, Dict, Any
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleMedicalRAG:
    def __init__(self, ollama_host="http://localhost:11434"):
        self.ollama_host = ollama_host
        self.medical_documents = [
            {
                "title": "Diabetes Management Guidelines",
                "content": "Type 2 diabetes is a chronic condition that affects how your body processes blood sugar. Management includes regular blood glucose monitoring, medication adherence, dietary modifications, and regular exercise. Key medications include metformin, sulfonylureas, and insulin therapy when needed."
            },
            {
                "title": "Hypertension Treatment Protocol",
                "content": "Hypertension, or high blood pressure, is defined as systolic pressure ≥140 mmHg or diastolic pressure ≥90 mmHg. First-line treatment includes ACE inhibitors, ARBs, thiazide diuretics, or calcium channel blockers. Lifestyle modifications such as DASH diet, sodium restriction, and regular exercise are essential."
            },
            {
                "title": "COVID-19 Prevention Strategies",
                "content": "COVID-19 prevention includes vaccination, wearing masks in crowded indoor settings, maintaining physical distance, frequent hand washing, and staying home when symptomatic. High-risk individuals should consider additional precautions and early treatment with antiviral medications."
            },
            {
                "title": "Cardiovascular Disease Risk Assessment",
                "content": "Cardiovascular disease risk factors include age, gender, family history, smoking, hypertension, diabetes, dyslipidemia, and physical inactivity. Risk assessment tools like the Framingham Risk Score help determine 10-year cardiovascular risk and guide treatment decisions."
            }
        ]
        
    def get_embeddings(self, text: str, model: str = "tinyllama:1.1b") -> List[float]:
        """Get embeddings for text using Ollama"""
        try:
            url = f"{self.ollama_host}/api/embeddings"
            payload = {
                "model": model,
                "prompt": text
            }
            response = requests.post(url, json=payload, timeout=30)
            response.raise_for_status()
            return response.json()["embedding"]
        except Exception as e:
            logger.error(f"Error getting embeddings: {e}")
            return []
    
    def cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        if not a or not b or len(a) != len(b):
            return 0.0
        
        dot_product = sum(x * y for x, y in zip(a, b))
        magnitude_a = sum(x * x for x in a) ** 0.5
        magnitude_b = sum(y * y for y in b) ** 0.5
        
        if magnitude_a == 0 or magnitude_b == 0:
            return 0.0
        
        return dot_product / (magnitude_a * magnitude_b)
    
    def search_documents(self, query: str, top_k: int = 2) -> List[Dict[str, Any]]:
        """Search for relevant documents based on query"""
        logger.info(f"Searching for: {query}")
        
        # Get query embedding
        query_embedding = self.get_embeddings(query)
        if not query_embedding:
            logger.error("Failed to get query embedding")
            return []
        
        # Calculate similarities
        results = []
        for doc in self.medical_documents:
            doc_embedding = self.get_embeddings(doc["content"])
            if doc_embedding:
                similarity = self.cosine_similarity(query_embedding, doc_embedding)
                results.append({
                    "title": doc["title"],
                    "content": doc["content"],
                    "similarity": similarity
                })
        
        # Sort by similarity and return top_k
        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]
    
    def generate_answer(self, query: str, context_docs: List[Dict[str, Any]], model: str = "tinyllama:1.1b") -> str:
        """Generate answer using Ollama LLM with retrieved context"""
        try:
            # Prepare context
            context = "\n\n".join([f"Title: {doc['title']}\nContent: {doc['content']}" for doc in context_docs])
            
            prompt = f"""You are a medical AI assistant. Based on the following medical literature, please answer the user's question accurately and helpfully.

Medical Literature Context:
{context}

User Question: {query}

Please provide a comprehensive answer based on the medical literature provided. If the context doesn't contain enough information to answer the question, please say so."""

            url = f"{self.ollama_host}/api/generate"
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": False
            }
            
            response = requests.post(url, json=payload, timeout=60)
            response.raise_for_status()
            return response.json()["response"]
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return f"Sorry, I encountered an error while generating the answer: {str(e)}"
    
    def ask_question(self, question: str) -> Dict[str, Any]:
        """Main method to ask a question and get an answer"""
        logger.info(f"Processing question: {question}")
        
        # Search for relevant documents
        relevant_docs = self.search_documents(question, top_k=2)
        
        if not relevant_docs:
            return {
                "question": question,
                "answer": "I couldn't find relevant medical literature to answer your question.",
                "sources": []
            }
        
        # Generate answer
        answer = self.generate_answer(question, relevant_docs)
        
        return {
            "question": question,
            "answer": answer,
            "sources": [{"title": doc["title"], "similarity": doc["similarity"]} for doc in relevant_docs]
        }

def main():
    """Demo the RAG system"""
    print("🏥 Simple Medical RAG System Demo")
    print("=" * 50)
    
    # Initialize RAG system
    rag = SimpleMedicalRAG()
    
    # Test questions
    test_questions = [
        "What are the treatment options for diabetes?",
        "How can I prevent COVID-19?",
        "What are the risk factors for heart disease?",
        "How is high blood pressure treated?"
    ]
    
    for question in test_questions:
        print(f"\n❓ Question: {question}")
        result = rag.ask_question(question)
        print(f"💡 Answer: {result['answer']}")
        print(f"📚 Sources: {[s['title'] for s in result['sources']]}")
        print("-" * 50)
    
    # Interactive mode
    print("\n🔄 Interactive Mode (type 'quit' to exit)")
    while True:
        question = input("\n❓ Ask a medical question: ").strip()
        if question.lower() in ['quit', 'exit', 'q']:
            break
        
        if question:
            result = rag.ask_question(question)
            print(f"\n💡 Answer: {result['answer']}")
            print(f"📚 Sources: {[s['title'] for s in result['sources']]}")

if __name__ == "__main__":
    main()
