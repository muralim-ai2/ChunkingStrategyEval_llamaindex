import os
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, status
from fastapi.responses import JSONResponse
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

from schema.models import (
    HealthResponse,
    PDFUploadResponse,
    IndexRequest,
    IndexResponse,
    QueryRequest,
    QueryResponse,
    ErrorResponse
)
from services.textract_service import TextractService
from services.opensearch_service import OpenSearchService
from services.bedrock_service import BedrockEmbeddingService, BedrockLLMService
from services.rag_service import RAGService

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Application settings from environment variables."""

    # AWS Configuration
    aws_region: str = os.getenv("AWS_REGION", "us-east-1")
    aws_access_key_id: str = os.getenv("AWS_ACCESS_KEY_ID", "")
    aws_secret_access_key: str = os.getenv("AWS_SECRET_ACCESS_KEY", "")

    # Bedrock Configuration
    bedrock_embedding_model_id: str = os.getenv(
        "BEDROCK_EMBEDDING_MODEL_ID",
        "amazon.titan-embed-text-v1"
    )
    bedrock_llm_model_id: str = os.getenv(
        "BEDROCK_LLM_MODEL_ID",
        "anthropic.claude-3-sonnet-20240229-v1:0"
    )
    bedrock_region: str = os.getenv("BEDROCK_REGION", "us-east-1")

    # Textract Configuration
    textract_region: str = os.getenv("TEXTRACT_REGION", "us-east-1")

    # OpenSearch Configuration
    opensearch_endpoint: str = os.getenv("OPENSEARCH_ENDPOINT", "")
    opensearch_index_name: str = os.getenv("OPENSEARCH_INDEX_NAME", "rag-documents")
    opensearch_port: int = int(os.getenv("OPENSEARCH_PORT", "443"))
    opensearch_use_ssl: bool = os.getenv("OPENSEARCH_USE_SSL", "true").lower() == "true"

    # Application Configuration
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "512"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "50"))
    app_host: str = os.getenv("APP_HOST", "0.0.0.0")
    app_port: int = int(os.getenv("APP_PORT", "8000"))

    # Data Directory
    data_dir: str = os.getenv("DATA_DIR", "./data")


# Global settings instance
settings = Settings()

# Global service instances
textract_service: TextractService = None
opensearch_service: OpenSearchService = None
embedding_service: BedrockEmbeddingService = None
llm_service: BedrockLLMService = None
rag_service: RAGService = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for FastAPI application.
    Initializes and cleans up services.
    """
    global textract_service, opensearch_service, embedding_service, llm_service, rag_service

    logger.info("Initializing application services...")

    try:
        # Initialize Textract service
        textract_service = TextractService(region_name=settings.textract_region)

        # Initialize OpenSearch service
        opensearch_service = OpenSearchService(
            endpoint=settings.opensearch_endpoint,
            region=settings.aws_region,
            index_name=settings.opensearch_index_name,
            port=settings.opensearch_port,
            use_ssl=settings.opensearch_use_ssl
        )

        # Create OpenSearch index if it doesn't exist
        opensearch_service.create_index(dimension=1536)  # Titan embeddings dimension

        # Initialize Bedrock embedding service
        embedding_service = BedrockEmbeddingService(
            model_id=settings.bedrock_embedding_model_id,
            region=settings.bedrock_region,
            aws_access_key_id=settings.aws_access_key_id or None,
            aws_secret_access_key=settings.aws_secret_access_key or None
        )

        # Initialize Bedrock LLM service
        llm_service = BedrockLLMService(
            model_id=settings.bedrock_llm_model_id,
            region=settings.bedrock_region,
            aws_access_key_id=settings.aws_access_key_id or None,
            aws_secret_access_key=settings.aws_secret_access_key or None
        )

        # Initialize RAG service
        rag_service = RAGService(
            textract_service=textract_service,
            opensearch_service=opensearch_service,
            embedding_service=embedding_service,
            llm_service=llm_service,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap
        )

        # Ensure data directory exists
        Path(settings.data_dir).mkdir(parents=True, exist_ok=True)

        logger.info("All services initialized successfully")

    except Exception as e:
        logger.error(f"Error initializing services: {str(e)}")
        raise

    yield

    # Cleanup
    logger.info("Shutting down application...")


# Create FastAPI application with lifespan
app = FastAPI(
    title="Amazon RAG API",
    description="RAG system using LlamaIndex with Amazon Textract, Bedrock, and OpenSearch",
    version="1.0.0",
    lifespan=lifespan
)


# Dependency injection functions
def get_rag_service() -> RAGService:
    """Dependency injection for RAG service."""
    if rag_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service not initialized"
        )
    return rag_service


def get_opensearch_service() -> OpenSearchService:
    """Dependency injection for OpenSearch service."""
    if opensearch_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OpenSearch service not initialized"
        )
    return opensearch_service


# API Endpoints

@app.get("/health", response_model=HealthResponse)
async def health_check(
    opensearch_svc: Annotated[OpenSearchService, Depends(get_opensearch_service)]
):
    """
    Health check endpoint.
    Returns the status of all services.
    """
    opensearch_healthy = opensearch_svc.health_check()

    return HealthResponse(
        status="healthy" if opensearch_healthy else "degraded",
        timestamp=datetime.utcnow(),
        services={
            "textract": "initialized",
            "opensearch": "healthy" if opensearch_healthy else "unhealthy",
            "bedrock_embeddings": "initialized",
            "bedrock_llm": "initialized",
            "rag_service": "initialized"
        }
    )


@app.post("/load-pdf", response_model=PDFUploadResponse)
async def load_pdf(
    file: UploadFile = File(...),
    rag_svc: Annotated[RAGService, Depends(get_rag_service)] = None
):
    """
    Upload and process a PDF file using Amazon Textract.

    Args:
        file: PDF file to upload

    Returns:
        Processing results including document ID
    """
    try:
        # Validate file type
        if not file.filename.endswith('.pdf'):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only PDF files are supported"
            )

        # Save uploaded file
        file_path = Path(settings.data_dir) / file.filename
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)

        logger.info(f"Saved uploaded file: {file.filename}")

        # Process PDF with Textract
        result = await rag_svc.process_pdf(str(file_path), file.filename)

        return PDFUploadResponse(
            success=True,
            message="PDF processed successfully",
            filename=result['filename'],
            pages_processed=result['pages_processed'],
            text_length=result['text_length'],
            document_id=result['document_id']
        )

    except Exception as e:
        logger.error(f"Error processing PDF: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing PDF: {str(e)}"
        )


@app.post("/index", response_model=IndexResponse)
async def create_index(
    request: IndexRequest,
    rag_svc: Annotated[RAGService, Depends(get_rag_service)] = None
):
    """
    Create embeddings and index document chunks to OpenSearch.

    Args:
        request: Index request with document ID and chunking parameters

    Returns:
        Indexing results
    """
    try:
        result = await rag_svc.create_index(
            document_id=request.document_id,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap
        )

        return IndexResponse(
            success=True,
            message="Document indexed successfully",
            document_id=result['document_id'],
            chunks_created=result['chunks_created'],
            chunks_indexed=result['chunks_indexed']
        )

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Error indexing document: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error indexing document: {str(e)}"
        )


@app.post("/query", response_model=QueryResponse)
async def query_rag(
    request: QueryRequest,
    rag_svc: Annotated[RAGService, Depends(get_rag_service)] = None
):
    """
    Query the RAG system.

    Args:
        request: Query request with question and parameters

    Returns:
        Answer with source documents
    """
    try:
        result = await rag_svc.query(
            query_text=request.query,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold
        )

        return QueryResponse(
            success=True,
            query=result['query'],
            answer=result['answer'],
            sources=result['sources'],
            processing_time=result['processing_time']
        )

    except Exception as e:
        logger.error(f"Error querying RAG system: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error querying: {str(e)}"
        )


# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            detail=str(exc)
        ).dict()
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=True
    )
