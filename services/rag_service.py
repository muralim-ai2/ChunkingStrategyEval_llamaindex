import logging
import uuid
from typing import List, Dict, Any
from pathlib import Path

from llama_index.core import (
    Document,
    VectorStoreIndex,
    StorageContext,
    Settings
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.opensearch import OpensearchVectorStore

from services.textract_service import TextractService
from services.opensearch_service import OpenSearchService
from services.bedrock_service import BedrockEmbeddingService, BedrockLLMService

logger = logging.getLogger(__name__)


class RAGService:
    """Service for orchestrating RAG operations: document processing, indexing, and querying."""

    def __init__(
        self,
        textract_service: TextractService,
        opensearch_service: OpenSearchService,
        embedding_service: BedrockEmbeddingService,
        llm_service: BedrockLLMService,
        chunk_size: int = 512,
        chunk_overlap: int = 50
    ):
        """
        Initialize RAG service.

        Args:
            textract_service: Textract service instance
            opensearch_service: OpenSearch service instance
            embedding_service: Bedrock embedding service instance
            llm_service: Bedrock LLM service instance
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.textract_service = textract_service
        self.opensearch_service = opensearch_service
        self.embedding_service = embedding_service
        self.llm_service = llm_service
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Set global settings for LlamaIndex
        Settings.embed_model = self.embedding_service.get_embedding_model()
        Settings.llm = self.llm_service.get_llm()
        Settings.chunk_size = chunk_size
        Settings.chunk_overlap = chunk_overlap

        # Storage for documents
        self.documents_store: Dict[str, Dict[str, Any]] = {}

        logger.info(
            f"RAG service initialized - chunk_size: {chunk_size}, "
            f"chunk_overlap: {chunk_overlap}"
        )

    async def process_pdf(self, pdf_path: str, filename: str) -> Dict[str, Any]:
        """
        Process a PDF file using Textract.

        Args:
            pdf_path: Path to the PDF file
            filename: Name of the file

        Returns:
            Dictionary with processing results and document ID
        """
        try:
            # Extract text using Textract
            extraction_result = self.textract_service.extract_text_from_pdf(pdf_path)

            # Generate document ID
            doc_id = str(uuid.uuid4())

            # Store document metadata
            self.documents_store[doc_id] = {
                'filename': filename,
                'full_text': extraction_result['full_text'],
                'pages': extraction_result['pages'],
                'page_count': extraction_result['page_count'],
                'pdf_path': pdf_path
            }

            logger.info(f"Processed PDF {filename} - Document ID: {doc_id}")

            return {
                'document_id': doc_id,
                'pages_processed': extraction_result['page_count'],
                'text_length': len(extraction_result['full_text']),
                'filename': filename
            }

        except Exception as e:
            logger.error(f"Error processing PDF {filename}: {str(e)}")
            raise

    async def create_index(
        self,
        document_id: str,
        chunk_size: int = None,
        chunk_overlap: int = None
    ) -> Dict[str, Any]:
        """
        Create embeddings and index document chunks to OpenSearch.

        Args:
            document_id: ID of the document to index
            chunk_size: Optional custom chunk size
            chunk_overlap: Optional custom chunk overlap

        Returns:
            Dictionary with indexing results
        """
        try:
            # Get document from store
            if document_id not in self.documents_store:
                raise ValueError(f"Document {document_id} not found")

            doc_data = self.documents_store[document_id]

            # Create LlamaIndex Document
            document = Document(
                text=doc_data['full_text'],
                metadata={
                    'filename': doc_data['filename'],
                    'page_count': doc_data['page_count'],
                    'document_id': document_id
                }
            )

            # Use custom chunk sizes if provided
            chunk_size = chunk_size or self.chunk_size
            chunk_overlap = chunk_overlap or self.chunk_overlap

            # Create node parser (splitter)
            splitter = SentenceSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )

            # Parse document into nodes (chunks)
            nodes = splitter.get_nodes_from_documents([document])

            logger.info(f"Created {len(nodes)} chunks from document {document_id}")

            # Create OpenSearch vector store
            vector_store = OpensearchVectorStore(
                client=self.opensearch_service.get_client(),
                index_name=self.opensearch_service.index_name,
                dimension=1536  # Titan embeddings dimension
            )

            # Create storage context
            storage_context = StorageContext.from_defaults(
                vector_store=vector_store
            )

            # Create index from nodes
            index = VectorStoreIndex(
                nodes=nodes,
                storage_context=storage_context,
                show_progress=True
            )

            # Store index reference
            self.documents_store[document_id]['index'] = index
            self.documents_store[document_id]['chunks_count'] = len(nodes)

            logger.info(f"Indexed {len(nodes)} chunks for document {document_id}")

            return {
                'document_id': document_id,
                'chunks_created': len(nodes),
                'chunks_indexed': len(nodes)
            }

        except Exception as e:
            logger.error(f"Error indexing document {document_id}: {str(e)}")
            raise

    async def query(
        self,
        query_text: str,
        top_k: int = 5,
        similarity_threshold: float = 0.7
    ) -> Dict[str, Any]:
        """
        Query the RAG system.

        Args:
            query_text: Question to ask
            top_k: Number of relevant chunks to retrieve
            similarity_threshold: Minimum similarity score

        Returns:
            Dictionary with answer and source documents
        """
        try:
            import time
            start_time = time.time()

            # Create OpenSearch vector store
            vector_store = OpensearchVectorStore(
                client=self.opensearch_service.get_client(),
                index_name=self.opensearch_service.index_name,
                dimension=1536
            )

            # Load index from OpenSearch
            index = VectorStoreIndex.from_vector_store(vector_store)

            # Create query engine
            query_engine = index.as_query_engine(
                similarity_top_k=top_k,
                response_mode="compact"
            )

            # Execute query
            response = query_engine.query(query_text)

            # Extract source documents
            sources = []
            for node in response.source_nodes:
                sources.append({
                    'content': node.node.text,
                    'score': node.score,
                    'metadata': node.node.metadata
                })

            processing_time = time.time() - start_time

            logger.info(f"Query processed in {processing_time:.2f}s - Retrieved {len(sources)} sources")

            return {
                'query': query_text,
                'answer': str(response),
                'sources': sources,
                'processing_time': processing_time
            }

        except Exception as e:
            logger.error(f"Error querying RAG system: {str(e)}")
            raise
