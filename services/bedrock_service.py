import logging
from llama_index.embeddings.bedrock import BedrockEmbedding
from llama_index.llms.bedrock import Bedrock

logger = logging.getLogger(__name__)


class BedrockEmbeddingService:
    """Service for managing Amazon Bedrock embeddings."""

    def __init__(
        self,
        model_id: str,
        region: str,
        aws_access_key_id: str = None,
        aws_secret_access_key: str = None
    ):
        """
        Initialize Bedrock embedding service.

        Args:
            model_id: Bedrock embedding model ID (e.g., amazon.titan-embed-text-v1)
            region: AWS region
            aws_access_key_id: Optional AWS access key
            aws_secret_access_key: Optional AWS secret key
        """
        self.model_id = model_id
        self.region = region

        # Initialize Bedrock embedding model
        self.embed_model = BedrockEmbedding(
            model_name=model_id,
            region_name=region,
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key
        )

        logger.info(f"Bedrock embedding service initialized - model: {model_id}, region: {region}")

    def get_embedding_model(self):
        """
        Get the embedding model instance.

        Returns:
            BedrockEmbedding instance
        """
        return self.embed_model


class BedrockLLMService:
    """Service for managing Amazon Bedrock LLM."""

    def __init__(
        self,
        model_id: str,
        region: str,
        aws_access_key_id: str = None,
        aws_secret_access_key: str = None,
        temperature: float = 0.1,
        max_tokens: int = 512
    ):
        """
        Initialize Bedrock LLM service.

        Args:
            model_id: Bedrock LLM model ID (e.g., anthropic.claude-3-sonnet-20240229-v1:0)
            region: AWS region
            aws_access_key_id: Optional AWS access key
            aws_secret_access_key: Optional AWS secret key
            temperature: Temperature for generation
            max_tokens: Maximum tokens to generate
        """
        self.model_id = model_id
        self.region = region

        # Initialize Bedrock LLM
        self.llm = Bedrock(
            model=model_id,
            region_name=region,
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            temperature=temperature,
            max_tokens=max_tokens
        )

        logger.info(f"Bedrock LLM service initialized - model: {model_id}, region: {region}")

    def get_llm(self):
        """
        Get the LLM instance.

        Returns:
            Bedrock LLM instance
        """
        return self.llm
