# 🏥 Medical Literature RAG System

## 🎯 Project Overview

This project demonstrates a **Retrieval-Augmented Generation (RAG)** system for medical literature search, built to address key skill gaps in healthcare AI applications. The system combines semantic search with local LLM inference to provide accurate, context-aware answers to medical questions.

## 🚀 Key Features

- **Semantic Search**: Uses vector embeddings for intelligent document retrieval
- **Local LLM Integration**: Works with Ollama models (tinyllama:1.1b)
- **Healthcare Focus**: Pre-loaded with medical literature and guidelines
- **Interactive Interface**: Command-line and Streamlit web interface
- **Memory Efficient**: Optimized for systems with limited RAM

## 🛠️ Technical Stack

### Core Technologies
- **Python 3.11** - Main programming language
- **Ollama** - Local LLM inference engine
- **NumPy** - Vector operations and similarity calculations
- **Streamlit** - Web interface (optional)

### Models Used
- **tinyllama:1.1b** - Lightweight model for text generation and embeddings
- **Vector Embeddings** - Custom implementation for document similarity

## 📁 Project Structure

```
01_medical_rag/
├── main.py                 # Full-featured RAG system with LangChain
├── simple_rag_demo.py      # Simplified RAG implementation
├── streamlit_app.py        # Web interface
├── Medical_RAG_Demo.ipynb  # Jupyter notebook demo
├── requirements.txt        # Python dependencies
└── README.md              # This documentation
```

## 🏃‍♂️ Quick Start

### Prerequisites
- Python 3.11+
- Ollama installed and running
- tinyllama:1.1b model downloaded

### Installation
```bash
# Install dependencies
pip install -r requirements.txt

# Download the model (if not already done)
ollama pull tinyllama:1.1b
```

### Running the Demo
```bash
# Run the simple RAG demo
python simple_rag_demo.py

# Run the Streamlit web app
streamlit run streamlit_app.py

# Run the full LangChain version
python main.py
```

## 🔧 How It Works

### 1. Document Processing
- Medical documents are pre-loaded into the system
- Each document is converted to vector embeddings
- Embeddings are stored for similarity search

### 2. Query Processing
- User questions are converted to embeddings
- Cosine similarity is calculated against all documents
- Top-k most relevant documents are retrieved

### 3. Answer Generation
- Retrieved documents provide context
- LLM generates answers based on context + question
- Sources are cited for transparency

## 📊 Performance Metrics

### System Requirements
- **RAM**: ~2GB (with tinyllama:1.1b)
- **Storage**: ~1GB for model and dependencies
- **CPU**: Any modern processor

### Response Quality
- **Accuracy**: High for medical facts (context-dependent)
- **Speed**: ~2-5 seconds per query
- **Relevance**: Good semantic matching

## 🎓 Learning Outcomes

### RAG Architecture Understanding
- **Retrieval**: Vector similarity search
- **Augmentation**: Context injection
- **Generation**: LLM-based answer synthesis

### Healthcare AI Applications
- Medical literature search
- Clinical decision support
- Patient education systems

### Technical Skills Developed
- Vector embeddings and similarity search
- Local LLM integration
- Healthcare-specific NLP
- End-to-end system design

## 🔍 Code Examples

### Basic Usage
```python
from simple_rag_demo import SimpleMedicalRAG

# Initialize the system
rag = SimpleMedicalRAG()

# Ask a question
question = "What are the treatment options for diabetes?"
answer, sources = rag.ask_question(question)
print(f"Answer: {answer}")
print(f"Sources: {sources}")
```

### Custom Document Addition
```python
# Add new medical document
new_doc = {
    "title": "Hypertension Guidelines",
    "content": "Blood pressure management includes lifestyle modifications..."
}
rag.add_document(new_doc)
```

## 🚧 Limitations & Improvements

### Current Limitations
- Limited to pre-loaded medical documents
- Basic embedding model (no fine-tuning)
- Single model for all tasks

### Potential Improvements
- **Vector Database**: Use ChromaDB or FAISS for better performance
- **Fine-tuned Embeddings**: Train on medical literature
- **Multi-model Architecture**: Separate models for retrieval and generation
- **Real-time Updates**: Dynamic document ingestion

## 🎯 Interview Talking Points

### Technical Deep Dive
1. **RAG Architecture**: Explain retrieval, augmentation, and generation phases
2. **Vector Similarity**: Discuss cosine similarity and embedding quality
3. **Healthcare Applications**: Real-world use cases in clinical settings
4. **Scalability**: How to handle larger document collections

### Business Value
- **Clinical Decision Support**: Faster access to medical literature
- **Patient Education**: Accurate, cited medical information
- **Research Acceleration**: Semantic search across medical papers

## 📚 Next Steps

1. **Project 2**: Patient Readmission Prediction ML Pipeline
2. **Project 3**: Medical Image Similarity Search with Vector DB
3. **Project 4**: Spark ETL for Large-scale Healthcare Data
4. **Project 5**: AWS MLOps Pipeline Deployment

## 🤝 Contributing

This is a learning project for interview preparation. Feel free to:
- Add more medical documents
- Improve the embedding quality
- Enhance the user interface
- Optimize for better performance

---

**Status**: ✅ Complete and Functional  
**Last Updated**: September 2024  
**Interview Ready**: Yes - Can demonstrate end-to-end RAG system
