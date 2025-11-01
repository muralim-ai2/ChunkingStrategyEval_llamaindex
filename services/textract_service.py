import boto3
import logging
from typing import Dict, List
from pathlib import Path

logger = logging.getLogger(__name__)


class TextractService:
    """Service for extracting text from PDFs using Amazon Textract."""

    def __init__(self, region_name: str):
        """
        Initialize Textract service.

        Args:
            region_name: AWS region for Textract
        """
        self.client = boto3.client('textract', region_name=region_name)
        logger.info(f"Textract service initialized in region: {region_name}")

    def extract_text_from_pdf(self, pdf_path: str) -> Dict[str, any]:
        """
        Extract text from a PDF file using Textract.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            Dictionary containing extracted text and metadata
        """
        try:
            # Read PDF file
            with open(pdf_path, 'rb') as document:
                pdf_bytes = document.read()

            logger.info(f"Processing PDF: {pdf_path}")

            # Call Textract for document text detection
            response = self.client.detect_document_text(
                Document={'Bytes': pdf_bytes}
            )

            # Extract text from blocks
            extracted_text = []
            page_texts = {}
            current_page = 1

            for block in response['Blocks']:
                if block['BlockType'] == 'LINE':
                    text = block.get('Text', '')
                    page_num = block.get('Page', current_page)

                    if page_num not in page_texts:
                        page_texts[page_num] = []

                    page_texts[page_num].append(text)
                    extracted_text.append(text)

            # Combine all text
            full_text = '\n'.join(extracted_text)

            # Combine text by page
            pages_text = {
                page: '\n'.join(texts)
                for page, texts in page_texts.items()
            }

            result = {
                'full_text': full_text,
                'pages': pages_text,
                'page_count': len(page_texts),
                'total_blocks': len(response['Blocks']),
                'document_metadata': response.get('DocumentMetadata', {})
            }

            logger.info(f"Successfully extracted text from {len(page_texts)} pages")
            return result

        except Exception as e:
            logger.error(f"Error extracting text from PDF: {str(e)}")
            raise

    def extract_text_multi_page(self, pdf_path: str, s3_bucket: str = None) -> Dict[str, any]:
        """
        Extract text from multi-page PDF using async Textract job.
        This method is for PDFs with many pages (>1).

        Args:
            pdf_path: Path to the PDF file
            s3_bucket: Optional S3 bucket if document is in S3

        Returns:
            Dictionary containing extracted text and metadata
        """
        # For synchronous operation, use detect_document_text
        # For async (multi-page PDFs), you would use start_document_text_detection
        # and get_document_text_detection

        # This is a simplified version - production code should handle
        # async operations for very large documents
        return self.extract_text_from_pdf(pdf_path)
