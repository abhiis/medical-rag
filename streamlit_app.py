#!/usr/bin/env python3
"""
Streamlit Web App for Medical Literature RAG System
"""

import streamlit as st
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from main import MedicalRAGSystem

# Page configuration
st.set_page_config(
    page_title="Medical Literature RAG System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .question-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .answer-box {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .source-box {
        background-color: #f8f9fa;
        padding: 0.5rem;
        border-radius: 0.3rem;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def initialize_rag_system():
    """Initialize the RAG system with caching"""
    return MedicalRAGSystem()

def main():
    """Main Streamlit app"""
    
    # Header
    st.markdown('<h1 class="main-header">🏥 Medical Literature RAG System</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Configuration")
        
        # Model selection
        model_name = st.selectbox(
            "Generation Model",
            ["gemma2:9b", "gemma2:2b", "llama3.1:8b"],
            index=0
        )
        
        embedding_model = st.selectbox(
            "Embedding Model",
            ["gemma2:2b", "gemma2:9b"],
            index=0
        )
        
        # Search parameters
        st.header("🔍 Search Parameters")
        k_docs = st.slider("Number of documents to retrieve", 1, 10, 3)
        
        # Initialize button
        if st.button("🚀 Initialize RAG System", type="primary"):
            with st.spinner("Initializing RAG system..."):
                try:
                    rag_system = MedicalRAGSystem(
                        model_name=model_name,
                        embedding_model=embedding_model
                    )
                    rag_system.initialize()
                    st.session_state.rag_system = rag_system
                    st.success("✅ RAG system initialized successfully!")
                except Exception as e:
                    st.error(f"❌ Error initializing RAG system: {e}")
    
    # Main content
    if 'rag_system' not in st.session_state:
        st.info("👈 Please initialize the RAG system using the sidebar")
        
        # Show sample questions
        st.header("📋 Sample Questions")
        sample_questions = [
            "What are the first-line treatments for hypertension?",
            "What are the side effects of metformin?",
            "How should diabetes be managed?",
            "What are the key considerations for cardiovascular drug trials?",
            "What are the drug interactions with metformin?",
            "How is blood pressure monitored in clinical trials?"
        ]
        
        for question in sample_questions:
            st.markdown(f"• {question}")
        
        return
    
    rag_system = st.session_state.rag_system
    
    # Question input
    st.header("💬 Ask a Medical Question")
    
    # Text input
    question = st.text_area(
        "Enter your medical question:",
        placeholder="e.g., What are the side effects of metformin?",
        height=100
    )
    
    # Quick question buttons
    st.subheader("🚀 Quick Questions")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("Hypertension Treatment"):
            question = "What are the first-line treatments for hypertension?"
    
    with col2:
        if st.button("Metformin Side Effects"):
            question = "What are the side effects of metformin?"
    
    with col3:
        if st.button("Diabetes Management"):
            question = "How should diabetes be managed?"
    
    # Process question
    if question:
        st.markdown(f'<div class="question-box"><strong>❓ Question:</strong> {question}</div>', unsafe_allow_html=True)
        
        if st.button("🔍 Search", type="primary"):
            with st.spinner("Searching medical literature..."):
                try:
                    response = rag_system.query(question)
                    
                    # Display answer
                    st.markdown(f'<div class="answer-box"><strong>🤖 Answer:</strong><br>{response["answer"]}</div>', unsafe_allow_html=True)
                    
                    # Display sources
                    if response['source_documents']:
                        st.subheader("📚 Sources")
                        for i, doc in enumerate(response['source_documents'], 1):
                            source = doc.metadata.get('source', 'Unknown')
                            doc_type = doc.metadata.get('type', 'Unknown')
                            content_preview = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                            
                            with st.expander(f"Source {i}: {source} ({doc_type})"):
                                st.markdown(f'<div class="source-box">{content_preview}</div>', unsafe_allow_html=True)
                    
                except Exception as e:
                    st.error(f"❌ Error processing question: {e}")
    
    # System information
    with st.expander("ℹ️ System Information"):
        st.markdown("""
        **Medical Literature RAG System**
        
        This system uses:
        - **RAG Architecture**: Retrieval-Augmented Generation for accurate medical information
        - **Local Models**: Ollama with Gemma and Llama models
        - **Vector Database**: ChromaDB for semantic search
        - **LangChain**: For orchestrating the RAG pipeline
        
        **Features:**
        - Semantic search over medical literature
        - Context-aware answers with source citations
        - Local processing for privacy and cost efficiency
        - Healthcare-specific document processing
        """)
        
        # Model information
        st.subheader("🤖 Model Information")
        st.write(f"**Generation Model**: {model_name}")
        st.write(f"**Embedding Model**: {embedding_model}")
        st.write(f"**Documents Retrieved**: {k_docs}")

if __name__ == "__main__":
    main()
