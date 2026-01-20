# aws_utils.py - AWS S3 and OpenSearch utilities for VectorSage
import boto3
import os
import base64
from io import BytesIO
from botocore.exceptions import ClientError
from opensearchpy import OpenSearch, RequestsHttpConnection
from requests_aws4auth import AWS4Auth
from sentence_transformers import SentenceTransformer
import json
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

# AWS Configuration
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_DEFAULT_REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
AWS_S3_BUCKET_NAME = os.getenv("AWS_S3_BUCKET_NAME")
AWS_OPENSEARCH_ENDPOINT = os.getenv("AWS_OPENSEARCH_ENDPOINT")
AWS_OPENSEARCH_INDEX = os.getenv("AWS_OPENSEARCH_INDEX", "vectorsage-documents")

class AWSVectorSage:
    """AWS integration utilities for VectorSage"""

    def __init__(self):
        self.s3_client = None
        self.opensearch_client = None
        self.model = SentenceTransformer("BAAI/bge-large-en-v1.5")

        # Initialize S3 client if credentials are available
        if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY:
            try:
                self.s3_client = boto3.client(
                    's3',
                    aws_access_key_id=AWS_ACCESS_KEY_ID,
                    aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
                    region_name=AWS_DEFAULT_REGION
                )
                print("✓ AWS S3 client initialized")
            except Exception as e:
                print(f"✗ Failed to initialize S3 client: {e}")

        # Initialize OpenSearch client if endpoint is available
        if AWS_OPENSEARCH_ENDPOINT:
            try:
                awsauth = AWS4Auth(
                    AWS_ACCESS_KEY_ID,
                    AWS_SECRET_ACCESS_KEY,
                    AWS_DEFAULT_REGION,
                    'es'
                )

                self.opensearch_client = OpenSearch(
                    hosts=[{'host': AWS_OPENSEARCH_ENDPOINT.replace('https://', ''), 'port': 443}],
                    http_auth=awsauth,
                    use_ssl=True,
                    verify_certs=True,
                    connection_class=RequestsHttpConnection
                )

                # Create index if it doesn't exist
                self._create_opensearch_index()
                print("✓ AWS OpenSearch client initialized")
            except Exception as e:
                print(f"✗ Failed to initialize OpenSearch client: {e}")

    def _create_opensearch_index(self):
        """Create OpenSearch index with proper mappings"""
        if not self.opensearch_client:
            return

        index_body = {
            "settings": {
                "index": {
                    "knn": True,
                    "knn.algo_param.ef_search": 512
                }
            },
            "mappings": {
                "properties": {
                    "vector": {
                        "type": "knn_vector",
                        "dimension": 1024,
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "nmslib"
                        }
                    },
                    "text": {"type": "text"},
                    "source": {"type": "keyword"},
                    "book": {"type": "keyword"},
                    "page": {"type": "integer"},
                    "type": {"type": "keyword"}
                }
            }
        }

        try:
            if not self.opensearch_client.indices.exists(index=AWS_OPENSEARCH_INDEX):
                self.opensearch_client.indices.create(
                    index=AWS_OPENSEARCH_INDEX,
                    body=index_body
                )
                print(f"✓ Created OpenSearch index: {AWS_OPENSEARCH_INDEX}")
        except Exception as e:
            print(f"✗ Failed to create OpenSearch index: {e}")

    # S3 Methods
    def upload_to_s3(self, file_content: str, file_name: str, content_type: str = "application/pdf") -> str:
        """Upload file content to S3 bucket"""
        if not self.s3_client or not AWS_S3_BUCKET_NAME:
            raise Exception("S3 client not initialized or bucket not configured")

        try:
            # Decode base64 if needed
            if "," in file_content:
                file_content = file_content.split(",")[1]
            file_bytes = base64.b64decode(file_content)

            # Upload to S3
            key = f"documents/{file_name}"
            self.s3_client.put_object(
                Bucket=AWS_S3_BUCKET_NAME,
                Key=key,
                Body=file_bytes,
                ContentType=content_type
            )

            s3_url = f"s3://{AWS_S3_BUCKET_NAME}/{key}"
            print(f"✓ Uploaded {file_name} to S3: {s3_url}")
            return s3_url

        except Exception as e:
            raise Exception(f"Failed to upload to S3: {e}")

    def download_from_s3(self, s3_key: str) -> bytes:
        """Download file from S3"""
        if not self.s3_client:
            raise Exception("S3 client not initialized")

        try:
            response = self.s3_client.get_object(Bucket=AWS_S3_BUCKET_NAME, Key=s3_key)
            return response['Body'].read()
        except Exception as e:
            raise Exception(f"Failed to download from S3: {e}")

    def list_s3_documents(self, prefix: str = "documents/") -> List[str]:
        """List documents in S3 bucket"""
        if not self.s3_client or not AWS_S3_BUCKET_NAME:
            return []

        try:
            response = self.s3_client.list_objects_v2(Bucket=AWS_S3_BUCKET_NAME, Prefix=prefix)
            if 'Contents' in response:
                return [obj['Key'].replace(prefix, '') for obj in response['Contents']]
            return []
        except Exception as e:
            print(f"Failed to list S3 documents: {e}")
            return []

    # OpenSearch Methods
    def index_document_opensearch(self, chunks: List[Dict[str, Any]], namespace: str = "default") -> int:
        """Index document chunks in OpenSearch"""
        if not self.opensearch_client:
            raise Exception("OpenSearch client not initialized")

        indexed_count = 0
        for chunk in chunks:
            try:
                doc = {
                    "vector": chunk["values"],
                    "text": chunk["metadata"]["text"],
                    "source": chunk["metadata"]["source"],
                    "book": chunk["metadata"].get("book", ""),
                    "page": chunk["metadata"].get("page", 0),
                    "type": chunk["metadata"].get("type", "text"),
                    "namespace": namespace
                }

                response = self.opensearch_client.index(
                    index=AWS_OPENSEARCH_INDEX,
                    id=chunk["id"],
                    body=doc
                )

                if response.get('result') == 'created':
                    indexed_count += 1

            except Exception as e:
                print(f"Failed to index chunk {chunk['id']}: {e}")

        print(f"✓ Indexed {indexed_count} chunks in OpenSearch")
        return indexed_count

    def search_opensearch(self, query: str, top_k: int = 5, namespace: Optional[str] = None) -> List[Dict[str, Any]]:
        """Search documents in OpenSearch"""
        if not self.opensearch_client:
            raise Exception("OpenSearch client not initialized")

        try:
            query_vector = self.model.encode(query).tolist()

            search_body = {
                "size": top_k,
                "query": {
                    "knn": {
                        "vector": {
                            "vector": query_vector,
                            "k": top_k
                        }
                    }
                }
            }

            if namespace:
                search_body["query"]["bool"] = {
                    "must": [
                        {"term": {"namespace": namespace}},
                        search_body["query"]["knn"]
                    ]
                }

            response = self.opensearch_client.search(
                index=AWS_OPENSEARCH_INDEX,
                body=search_body
            )

            results = []
            for hit in response['hits']['hits']:
                results.append({
                    "id": hit['_id'],
                    "score": hit['_score'],
                    "text": hit['_source']['text'],
                    "source": hit['_source']['source'],
                    "page": hit['_source'].get('page', 0),
                    "book": hit['_source'].get('book', '')
                })

            return results

        except Exception as e:
            raise Exception(f"OpenSearch search failed: {e}")

    def delete_opensearch_documents(self, source: str) -> int:
        """Delete documents from OpenSearch by source"""
        if not self.opensearch_client:
            raise Exception("OpenSearch client not initialized")

        try:
            response = self.opensearch_client.delete_by_query(
                index=AWS_OPENSEARCH_INDEX,
                body={
                    "query": {
                        "term": {"source": source}
                    }
                }
            )

            deleted_count = response.get('deleted', 0)
            print(f"✓ Deleted {deleted_count} documents from OpenSearch")
            return deleted_count

        except Exception as e:
            raise Exception(f"Failed to delete OpenSearch documents: {e}")

    def get_opensearch_stats(self) -> Dict[str, Any]:
        """Get OpenSearch index statistics"""
        if not self.opensearch_client:
            return {"error": "OpenSearch client not initialized"}

        try:
            stats = self.opensearch_client.indices.stats(index=AWS_OPENSEARCH_INDEX)
            index_stats = stats['indices'][AWS_OPENSEARCH_INDEX]['total']

            return {
                "total_documents": index_stats['docs']['count'],
                "total_size": index_stats['store']['size_in_bytes'],
                "index_health": "healthy"
            }
        except Exception as e:
            return {"error": str(e)}

# Global AWS instance
aws_vs = AWSVectorSage()