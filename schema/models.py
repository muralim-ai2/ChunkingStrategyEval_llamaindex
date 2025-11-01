from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class HealthResponse(BaseModel):
    status: str
    timestamp: datetime
    services: Dict[str, str]


class PDFUploadRequest(BaseModel):
    filename: str = Field(..., description="Name of the PDF file to process")


class PDFUploadResponse(BaseModel):
    success: bool
    message: str
    filename: str
    pages_processed: int
    text_length: int
    document_id: Optional[str] = None


class IndexRequest(BaseModel):
    document_id: str = Field(..., description="Document ID from PDF upload")
    chunk_size: Optional[int] = Field(512, description="Size of text chunks")
    chunk_overlap: Optional[int] = Field(50, description="Overlap between chunks")


class IndexResponse(BaseModel):
    success: bool
    message: str
    document_id: str
    chunks_created: int
    chunks_indexed: int


class QueryRequest(BaseModel):
    query: str = Field(..., description="Question to ask the RAG system")
    top_k: Optional[int] = Field(5, description="Number of relevant chunks to retrieve")
    similarity_threshold: Optional[float] = Field(0.7, description="Minimum similarity score")


class SourceDocument(BaseModel):
    content: str
    score: float
    metadata: Dict[str, Any]


class QueryResponse(BaseModel):
    success: bool
    query: str
    answer: str
    sources: List[SourceDocument]
    processing_time: float


class ErrorResponse(BaseModel):
    success: bool = False
    error: str
    detail: Optional[str] = None
