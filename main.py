#!/usr/bin/env python3
"""
Medical Literature RAG System
Project 1: Healthcare AI Interview Prep

This project demonstrates:
- RAG (Retrieval-Augmented Generation) architecture
- LangChain integration with local Ollama models
- Vector database for medical literature search
- Healthcare-specific NLP applications
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Any
import logging

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from langchain.vectorstores import Chroma
from langchain.embeddings import OllamaEmbeddings
from langchain.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
import streamlit as st

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MedicalRAGSystem:
    """
    Medical Literature RAG System using local Ollama models
    """
    
    def __init__(self, 
                 model_name: str = "gemma2:9b",
                 embedding_model: str = "gemma2:2b",
                 persist_directory: str = "./data/chroma_db"):
        """
        Initialize the RAG system
        
        Args:
            model_name: Ollama model for text generation
            embedding_model: Ollama model for embeddings
            persist_directory: Directory to persist vector database
        """
        self.model_name = model_name
        self.embedding_model = embedding_model
        self.persist_directory = persist_directory
        
        # Initialize components
        self.embeddings = None
        self.vectorstore = None
        self.llm = None
        self.qa_chain = None
        
        logger.info(f"Initializing Medical RAG System with {model_name}")
        
    def setup_models(self):
        """Setup Ollama models and embeddings"""
        try:
            # Initialize embeddings
            ollama_host = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
            if "host.docker.internal" in ollama_host:
                # Try alternative connection methods
                try:
                    import requests
                    response = requests.get("http://host.docker.internal:11434/api/tags", timeout=5)
                    if response.status_code != 200:
                        ollama_host = "http://172.17.0.1:11434"  # Docker bridge IP
                except:
                    ollama_host = "http://172.17.0.1:11434"  # Docker bridge IP
            
            self.embeddings = OllamaEmbeddings(
                model=self.embedding_model,
                base_url=ollama_host
            )
            logger.info(f"✅ Embeddings model {self.embedding_model} initialized")
            
            # Initialize LLM
            self.llm = Ollama(
                model=self.model_name,
                base_url=ollama_host
            )
            logger.info(f"✅ LLM model {self.model_name} initialized")
            
        except Exception as e:
            logger.error(f"❌ Error setting up models: {e}")
            raise
    
    def create_sample_medical_documents(self) -> List[Document]:
        """
        Create sample medical documents for demonstration
        In a real scenario, these would be loaded from medical literature
        """
        sample_docs = [
            Document(
                page_content="""
                Diabetes Management Guidelines:
                Type 2 diabetes is a chronic condition that affects how your body processes blood sugar.
                Management includes lifestyle modifications, oral medications, and insulin therapy.
                Key medications include metformin, sulfonylureas, and GLP-1 receptor agonists.
                Regular monitoring of HbA1c levels is essential for glycemic control.
                """,
                metadata={"source": "diabetes_guidelines", "type": "treatment"}
            ),
            Document(
                page_content="""
                Hypertension Treatment Protocol:
                Blood pressure management is crucial for cardiovascular health.
                First-line treatments include ACE inhibitors, ARBs, and calcium channel blockers.
                Lifestyle modifications include DASH diet, regular exercise, and sodium restriction.
                Target blood pressure is <130/80 mmHg for most patients.
                """,
                metadata={"source": "hypertension_protocol", "type": "treatment"}
            ),
            Document(
                page_content="""
                Drug Interactions with Metformin:
                Metformin is generally well-tolerated but can interact with certain medications.
                Avoid concurrent use with contrast agents due to risk of lactic acidosis.
                Monitor kidney function when used with nephrotoxic drugs.
                Common side effects include gastrointestinal upset and vitamin B12 deficiency.
                """,
                metadata={"source": "metformin_interactions", "type": "safety"}
            ),
            Document(
                page_content="""
                Clinical Trial Design for Cardiovascular Drugs:
                Phase III trials for cardiovascular drugs require large patient populations.
                Primary endpoints typically include major adverse cardiovascular events (MACE).
                Follow-up periods of 2-5 years are common for cardiovascular outcomes.
                Statistical power calculations must account for event rates and dropout.
                """,
                metadata={"source": "clinical_trial_design", "type": "research"}
            )
        ]
        
        logger.info(f"Created {len(sample_docs)} sample medical documents")
        return sample_docs
    
    def setup_vectorstore(self, documents: List[Document]):
        """Setup vector store with medical documents"""
        try:
            # Create text splitter
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len
            )
            
            # Split documents
            splits = text_splitter.split_documents(documents)
            logger.info(f"Split documents into {len(splits)} chunks")
            
            # Create vector store
            self.vectorstore = Chroma.from_documents(
                documents=splits,
                embedding=self.embeddings,
                persist_directory=self.persist_directory
            )
            
            # Persist the vector store
            self.vectorstore.persist()
            logger.info(f"✅ Vector store created and persisted to {self.persist_directory}")
            
        except Exception as e:
            logger.error(f"❌ Error setting up vector store: {e}")
            raise
    
    def setup_qa_chain(self):
        """Setup the question-answering chain"""
        try:
            # Create retriever
            retriever = self.vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 3}
            )
            
            # Create QA chain
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=retriever,
                return_source_documents=True
            )
            
            logger.info("✅ QA chain setup completed")
            
        except Exception as e:
            logger.error(f"❌ Error setting up QA chain: {e}")
            raise
    
    def query(self, question: str) -> Dict[str, Any]:
        """
        Query the RAG system with a medical question
        
        Args:
            question: Medical question to answer
            
        Returns:
            Dictionary with answer and source documents
        """
        try:
            if not self.qa_chain:
                raise ValueError("QA chain not initialized. Call setup_qa_chain() first.")
            
            logger.info(f"Processing question: {question}")
            
            # Get response from QA chain
            response = self.qa_chain({"query": question})
            
            return {
                "question": question,
                "answer": response["result"],
                "source_documents": response["source_documents"]
            }
            
        except Exception as e:
            logger.error(f"❌ Error processing query: {e}")
            return {
                "question": question,
                "answer": f"Error processing question: {str(e)}",
                "source_documents": []
            }
    
    def initialize(self):
        """Initialize the complete RAG system"""
        logger.info("🚀 Initializing Medical RAG System...")
        
        # Setup models
        self.setup_models()
        
        # Create sample documents
        documents = self.create_sample_medical_documents()
        
        # Setup vector store
        self.setup_vectorstore(documents)
        
        # Setup QA chain
        self.setup_qa_chain()
        
        logger.info("✅ Medical RAG System initialized successfully!")

def main():
    """Main function to run the RAG system"""
    print("🏥 Medical Literature RAG System")
    print("=" * 50)
    
    # Initialize RAG system
    rag_system = MedicalRAGSystem()
    rag_system.initialize()
    
    # Sample questions for testing
    sample_questions = [
        "What are the first-line treatments for hypertension?",
        "What are the side effects of metformin?",
        "How should diabetes be managed?",
        "What are the key considerations for cardiovascular drug trials?"
    ]
    
    print("\n📋 Sample Questions:")
    for i, question in enumerate(sample_questions, 1):
        print(f"{i}. {question}")
    
    print("\n💬 Interactive Mode:")
    print("Type your medical questions (or 'quit' to exit)")
    
    while True:
        try:
            question = input("\n❓ Your question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not question:
                continue
            
            # Process question
            response = rag_system.query(question)
            
            print(f"\n🤖 Answer: {response['answer']}")
            
            if response['source_documents']:
                print(f"\n📚 Sources:")
                for i, doc in enumerate(response['source_documents'], 1):
                    source = doc.metadata.get('source', 'Unknown')
                    print(f"  {i}. {source}")
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
