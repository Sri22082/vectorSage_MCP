# lambda_main.py - VectorSage MCP Server for AWS Lambda
import json
import os
import sys
from typing import Dict, Any

# Add current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import mcp
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """
    AWS Lambda handler for VectorSage MCP Server
    This handler processes MCP protocol messages via API Gateway
    """
    try:
        # Handle CORS preflight requests
        if event.get('httpMethod') == 'OPTIONS':
            return {
                'statusCode': 200,
                'headers': {
                    'Access-Control-Allow-Origin': '*',
                    'Access-Control-Allow-Methods': 'GET, POST, PUT, DELETE, OPTIONS',
                    'Access-Control-Allow-Headers': 'Content-Type, Authorization',
                    'Access-Control-Max-Age': '3600'
                },
                'body': ''
            }

        # Parse MCP request
        if event.get('httpMethod') == 'POST' and event.get('body'):
            try:
                mcp_request = json.loads(event.get('body', '{}'))

                # Route MCP requests to appropriate handlers
                response = handle_mcp_request(mcp_request)

                return {
                    'statusCode': 200,
                    'headers': {
                        'Content-Type': 'application/json',
                        'Access-Control-Allow-Origin': '*'
                    },
                    'body': json.dumps(response)
                }

            except json.JSONDecodeError:
                return {
                    'statusCode': 400,
                    'headers': {
                        'Content-Type': 'application/json',
                        'Access-Control-Allow-Origin': '*'
                    },
                    'body': json.dumps({
                        'error': 'Invalid JSON in request body'
                    })
                }

        # Health check endpoint
        if event.get('httpMethod') == 'GET' and event.get('path') == '/health':
            return {
                'statusCode': 200,
                'headers': {
                    'Content-Type': 'application/json',
                    'Access-Control-Allow-Origin': '*'
                },
                'body': json.dumps({
                    'status': 'healthy',
                    'service': 'VectorSage MCP Server',
                    'version': '1.0.0'
                })
            }

        # Default response for unsupported methods
        return {
            'statusCode': 405,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({
                'error': 'Method not allowed'
            })
        }

    except Exception as e:
        return {
            'statusCode': 500,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({
                'error': str(e)
            })
        }

def handle_mcp_request(request: Dict[str, Any]) -> Dict[str, Any]:
    """
    Handle MCP protocol requests
    This is a simplified version for Lambda - in production you'd want
    proper MCP protocol handling with JSON-RPC 2.0
    """
    method = request.get('method', '')
    params = request.get('params', {})

    try:
        # Route to appropriate tool based on method
        if method == 'list_documents':
            result = list_documents_lambda()
        elif method == 'knowledge_base_stats':
            result = knowledge_base_stats_lambda()
        elif method == 'search_knowledge_base':
            result = search_knowledge_base_lambda(
                params.get('query', ''),
                params.get('top_k', 5)
            )
        elif method == 'search_aws_knowledge_base':
            result = search_aws_knowledge_base_lambda(
                params.get('query', ''),
                params.get('top_k', 5),
                params.get('use_opensearch', False)
            )
        elif method == 'aws_knowledge_base_stats':
            result = aws_knowledge_base_stats_lambda()
        else:
            return {
                'jsonrpc': '2.0',
                'error': {
                    'code': -32601,
                    'message': f'Method {method} not found'
                },
                'id': request.get('id')
            }

        return {
            'jsonrpc': '2.0',
            'result': result,
            'id': request.get('id')
        }

    except Exception as e:
        return {
            'jsonrpc': '2.0',
            'error': {
                'code': -32000,
                'message': str(e)
            },
            'id': request.get('id')
        }

# Lambda-compatible versions of key functions
def list_documents_lambda():
    """List documents (Lambda-compatible version)"""
    try:
        from main import index, model

        broad_emb = model.encode("any document").tolist()
        results = index.query(vector=broad_emb, top_k=1000, include_metadata=True)

        sources = {}
        for m in results["matches"]:
            src = m["metadata"].get("source", "unknown.pdf")
            sources[src] = sources.get(src, 0) + 1

        return {
            "documents": [{"name": name, "chunks": count} for name, count in sorted(sources.items())],
            "total_documents": len(sources)
        }
    except Exception as e:
        return {"error": str(e)}

def knowledge_base_stats_lambda():
    """Get knowledge base stats (Lambda-compatible version)"""
    try:
        from main import index

        stats = index.describe_index_stats()
        return {
            "total_vectors": stats.get('total_vector_count', 0),
            "dimensions": stats.get('dimension', 384),
            "index_fullness": stats.get('index_fullness', 0.0)
        }
    except Exception as e:
        return {"error": str(e)}

def search_knowledge_base_lambda(query: str, top_k: int = 5):
    """Search knowledge base (Lambda-compatible version)"""
    try:
        from main import index, model

        emb = model.encode(query).tolist()
        results = index.query(vector=emb, top_k=top_k, include_metadata=True)

        excerpts = []
        for m in results["matches"]:
            text = m["metadata"]["text"][:400]
            excerpts.append({
                "source": m["metadata"]["source"],
                "text": text,
                "score": m["score"]
            })

        return {"results": excerpts}
    except Exception as e:
        return {"error": str(e)}

def search_aws_knowledge_base_lambda(query: str, top_k: int = 5, use_opensearch: bool = False):
    """Search AWS knowledge base (Lambda-compatible version)"""
    try:
        from aws_utils import aws_vs

        if use_opensearch and aws_vs.opensearch_client:
            results = aws_vs.search_opensearch(query, top_k)
            return {"results": results, "service": "opensearch"}
        else:
            return search_knowledge_base_lambda(query, top_k)
    except Exception as e:
        return {"error": str(e)}

def aws_knowledge_base_stats_lambda():
    """Get AWS knowledge base stats (Lambda-compatible version)"""
    try:
        from aws_utils import aws_vs
        from main import index

        stats = ["Pinecone: Available"]

        if aws_vs.s3_client:
            try:
                documents = aws_vs.list_s3_documents()
                stats.append(f"S3: {len(documents)} documents")
            except:
                stats.append("S3: Connection failed")
        else:
            stats.append("S3: Not configured")

        if aws_vs.opensearch_client:
            try:
                os_stats = aws_vs.get_opensearch_stats()
                if 'error' not in os_stats:
                    stats.append(f"OpenSearch: {os_stats['total_documents']} documents")
                else:
                    stats.append("OpenSearch: Connection failed")
            except:
                stats.append("OpenSearch: Connection failed")
        else:
            stats.append("OpenSearch: Not configured")

        return {"services": stats}
    except Exception as e:
        return {"error": str(e)}