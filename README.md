# Amazon RAG System with LlamaIndex

A production-ready Retrieval-Augmented Generation (RAG) system built with LlamaIndex and Amazon Web Services, featuring intelligent document processing, vector search, and natural language querying.

## Overview

This RAG system provides a complete pipeline for processing PDF documents, creating semantic embeddings, and enabling natural language queries over your document corpus. It leverages AWS services for scalability, reliability, and enterprise-grade performance.

## Features

- **PDF Processing**: Automated text extraction using Amazon Textract
- **Smart Chunking**: Configurable sentence-based text splitting (default 512 tokens with 50 token overlap)
- **Vector Embeddings**: High-quality embeddings via Amazon Bedrock (Titan Embeddings)
- **Vector Search**: Fast similarity search using Amazon OpenSearch with k-NN
- **AI-Powered Responses**: Natural language answers using Claude 3 Sonnet via Amazon Bedrock
- **RESTful API**: FastAPI-based endpoints with automatic documentation
- **Dependency Injection**: Clean architecture with proper service isolation
- **Async Support**: Asynchronous operations for better performance

## Architecture

```
┌─────────────┐
│   PDF File  │
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│ Amazon Textract │ ──► Text Extraction
└────────┬────────┘
         │
         ▼
┌──────────────────┐
│  Text Splitter   │ ──► 512-token Chunks
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Bedrock Embeddings│ ──► Vector Embeddings (1536-dim)
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  OpenSearch      │ ──► Vector Storage & k-NN Search
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Query Engine    │ ──► Retrieve + Generate Answer
└──────────────────┘
         │
         ▼
┌──────────────────┐
│  Claude 3 Sonnet │ ──► Natural Language Response
└──────────────────┘
```

## Project Structure

```
ChunkingStrategyEval_llamaindex/
├── data/                      # PDF storage directory
│   └── .gitkeep
├── services/                  # Service modules
│   ├── __init__.py
│   ├── textract_service.py   # Amazon Textract integration
│   ├── opensearch_service.py # OpenSearch client & operations
│   ├── bedrock_service.py    # Bedrock embeddings & LLM
│   └── rag_service.py        # RAG orchestration
├── schema/                    # Pydantic models
│   ├── __init__.py
│   └── models.py             # Request/Response schemas
├── main.py                    # FastAPI application
├── requirements.txt           # Python dependencies
├── .env.example              # Environment template
├── .gitignore
├── DEPLOYMENT.md             # Deployment instructions
└── README.md                 # This file
```

## API Endpoints

### 1. Health Check
```http
GET /health
```
Returns service status and health of all components.

### 2. Load PDF
```http
POST /load-pdf
Content-Type: multipart/form-data

file: <pdf-file>
```
Uploads and processes a PDF using Textract. Returns a `document_id`.

### 3. Index Document
```http
POST /index
Content-Type: application/json

{
  "document_id": "uuid",
  "chunk_size": 512,
  "chunk_overlap": 50
}
```
Creates embeddings and indexes document chunks to OpenSearch.

### 4. Query
```http
POST /query
Content-Type: application/json

{
  "query": "What is the main topic?",
  "top_k": 5,
  "similarity_threshold": 0.7
}
```
Queries the RAG system and returns an AI-generated answer with source citations.

## Quick Start

### Prerequisites

- Python 3.9+
- AWS Account with credentials configured
- Amazon Bedrock model access enabled
- Amazon OpenSearch domain created

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd ChunkingStrategyEval_llamaindex
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure environment:
```bash
cp .env.example .env
# Edit .env with your AWS configuration
```

5. Run the application:
```bash
python main.py
```

The API will be available at `http://localhost:8000`

## Configuration

Key environment variables in `.env`:

| Variable | Description | Default |
|----------|-------------|---------|
| `AWS_REGION` | AWS region for services | `us-east-1` |
| `BEDROCK_EMBEDDING_MODEL_ID` | Embedding model | `amazon.titan-embed-text-v1` |
| `BEDROCK_LLM_MODEL_ID` | LLM model | `anthropic.claude-3-sonnet-20240229-v1:0` |
| `OPENSEARCH_ENDPOINT` | OpenSearch domain endpoint | Required |
| `CHUNK_SIZE` | Text chunk size | `512` |
| `CHUNK_OVERLAP` | Overlap between chunks | `50` |

## Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for comprehensive deployment instructions including:
- AWS service setup (Textract, Bedrock, OpenSearch)
- Model access configuration
- Production deployment strategies
- Security best practices
- Cost optimization

## Technology Stack

- **Framework**: FastAPI 0.109.0
- **RAG Framework**: LlamaIndex 0.10.11
- **Cloud Services**:
  - Amazon Textract (Document processing)
  - Amazon Bedrock (Embeddings & LLM)
  - Amazon OpenSearch (Vector database)
- **Python SDK**: boto3, opensearch-py
- **Async Runtime**: uvicorn with async/await

## Use Cases

- **Document Q&A**: Ask questions about your PDF documents
- **Knowledge Base**: Build searchable knowledge repositories
- **Research Assistant**: Query academic papers and research documents
- **Legal Document Analysis**: Search and analyze contracts and legal texts
- **Technical Documentation**: Create intelligent documentation search

## Performance Characteristics

- **Chunk Size**: 512 tokens (optimized for semantic coherence)
- **Embedding Dimension**: 1536 (Titan Embeddings)
- **Vector Search**: HNSW algorithm (fast approximate k-NN)
- **Context Window**: Retrieves top-k most relevant chunks
- **Response Generation**: Claude 3 Sonnet (balanced speed/quality)

## Development

### Running Tests
```bash
pytest
```

### Code Style
```bash
black .
flake8 .
```

### API Documentation
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

MIT License - see LICENSE file for details

## Acknowledgments

- Built with [LlamaIndex](https://www.llamaindex.ai/)
- Powered by [Amazon Bedrock](https://aws.amazon.com/bedrock/)
- Vector search via [Amazon OpenSearch](https://aws.amazon.com/opensearch-service/)

## Support

For issues, questions, or contributions, please open an issue on GitHub.
