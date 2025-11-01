import logging
from typing import Optional
from opensearchpy import OpenSearch, RequestsHttpConnection
from requests_aws4auth import AWS4Auth
import boto3

logger = logging.getLogger(__name__)


class OpenSearchService:
    """Service for managing OpenSearch connections and operations."""

    def __init__(
        self,
        endpoint: str,
        region: str,
        index_name: str = "rag-documents",
        port: int = 443,
        use_ssl: bool = True
    ):
        """
        Initialize OpenSearch service.

        Args:
            endpoint: OpenSearch domain endpoint
            region: AWS region
            index_name: Name of the index to use
            port: OpenSearch port (default: 443)
            use_ssl: Whether to use SSL (default: True)
        """
        self.endpoint = endpoint
        self.region = region
        self.index_name = index_name
        self.port = port
        self.use_ssl = use_ssl

        # Get AWS credentials for authentication
        credentials = boto3.Session().get_credentials()
        self.awsauth = AWS4Auth(
            credentials.access_key,
            credentials.secret_key,
            region,
            'es',
            session_token=credentials.token
        )

        # Create OpenSearch client
        self.client = OpenSearch(
            hosts=[{'host': endpoint, 'port': port}],
            http_auth=self.awsauth,
            use_ssl=use_ssl,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
            timeout=30
        )

        logger.info(f"OpenSearch service initialized - endpoint: {endpoint}, index: {index_name}")

    def create_index(self, dimension: int = 1536):
        """
        Create the OpenSearch index with vector search configuration.

        Args:
            dimension: Dimension of the embedding vectors
        """
        index_body = {
            "settings": {
                "index": {
                    "knn": True,
                    "knn.algo_param.ef_search": 100
                }
            },
            "mappings": {
                "properties": {
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": dimension,
                        "method": {
                            "name": "hnsw",
                            "space_type": "l2",
                            "engine": "nmslib",
                            "parameters": {
                                "ef_construction": 128,
                                "m": 24
                            }
                        }
                    },
                    "text": {
                        "type": "text"
                    },
                    "metadata": {
                        "type": "object",
                        "enabled": True
                    }
                }
            }
        }

        try:
            if not self.client.indices.exists(index=self.index_name):
                self.client.indices.create(index=self.index_name, body=index_body)
                logger.info(f"Created index: {self.index_name}")
            else:
                logger.info(f"Index {self.index_name} already exists")
        except Exception as e:
            logger.error(f"Error creating index: {str(e)}")
            raise

    def delete_index(self):
        """Delete the OpenSearch index."""
        try:
            if self.client.indices.exists(index=self.index_name):
                self.client.indices.delete(index=self.index_name)
                logger.info(f"Deleted index: {self.index_name}")
        except Exception as e:
            logger.error(f"Error deleting index: {str(e)}")
            raise

    def health_check(self) -> bool:
        """
        Check if OpenSearch cluster is healthy.

        Returns:
            True if healthy, False otherwise
        """
        try:
            health = self.client.cluster.health()
            status = health.get('status', 'red')
            logger.info(f"OpenSearch cluster status: {status}")
            return status in ['green', 'yellow']
        except Exception as e:
            logger.error(f"OpenSearch health check failed: {str(e)}")
            return False

    def get_client(self) -> OpenSearch:
        """
        Get the OpenSearch client instance.

        Returns:
            OpenSearch client
        """
        return self.client
