# main.py - VectorSage MCP RAG Server with AWS Integration
from fastmcp import FastMCP, Context
import base64
import pdfplumber
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
import os
import json
from dotenv import load_dotenv
import time
import re
from io import BytesIO
from langchain_text_splitters import RecursiveCharacterTextSplitter
from aws_utils import aws_vs

load_dotenv()


# ----------------------------------------------------------------------
# Global Configuration 
# ----------------------------------------------------------------------

mcp = FastMCP(name="VectorSage")
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
index = pc.Index(PINECONE_INDEX_NAME)    
model = SentenceTransformer("BAAI/bge-large-en-v1.5")

# ----------------------------------------------------------------------
# HELPER FUNCTIONS
# ----------------------------------------------------------------------
def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def clean_text_pdf(text: str) -> str:
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^Page \d+', '', text, flags=re.MULTILINE | re.IGNORECASE)
    text = re.sub(r'(\w+)-\n\s*(\w+)', r'\1\2', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'[©®™•※★]', '', text)
    return text.strip()

# ----------------------------------------------------------------------
# TOOLS
# ----------------------------------------------------------------------
@mcp.tool()
def list_documents() -> str:
    """List all documents currently in the knowledge base using Pinecone stats API."""
    try:
        stats = index.describe_index_stats()
        
        documents = {}
        
        # Get namespace stats (has vector counts per namespace)
        if hasattr(stats, 'namespaces'):
            namespaces = stats.namespaces
        else:
            namespaces = {}
        
        # For each namespace, sample vectors to get source metadata
        for ns_name, ns_stats in namespaces.items():
            try:
                # Query sample vectors
                sample_emb = model.encode("document content").tolist()
                results = index.query(
                    vector=sample_emb,
                    top_k=50,
                    include_metadata=True,
                    namespace=ns_name
                )
                
                for match in results["matches"]:
                    src = match["metadata"].get("source", "unknown")
                    if src not in documents:
                        documents[src] = {"namespaces": set(), "total_chunks": 0}
                    documents[src]["namespaces"].add(ns_name)
                    documents[src]["total_chunks"] = ns_stats.vector_count
                    
            except:
                continue
        
        if not documents:
            return f"No documents with 'source' metadata found.\nTotal vectors: {stats.total_vector_count}"
        
        # Format
        summary = f"Found {len(documents)} document(s):\n\n"
        for doc, info in documents.items():
            summary += f"• {doc}\n  └─ Namespaces: {', '.join(sorted(info['namespaces']))}\n\n"
        
        return summary + f"\nTotal KB vectors: {stats.total_vector_count:,}"
        
    except Exception as e:
        return f"Error: {str(e)}"



@mcp.tool()
def knowledge_base_stats() -> str:
    """Show current knowledge base  health."""
    try:
        stats = index.describe_index_stats()
        return f"""Knowledge Base Status:
• Total vectors: {stats.get('total_vector_count', 0):,}
• Dimensions: {stats.get('dimension', 384)}
• Index fullness: {stats.get('index_fullness', 0.0):.3f}
• Namespaces: {list(stats.get('namespaces', {}).keys()) or ['default']}"""
    except Exception as e:
        return f"Error getting stats: {str(e)}"


@mcp.tool()
def summarize_document(document_name: str) -> str:
    """
    Summarize a specific document. 
    If the name is wrong or missing, I'll help you find the right one.
    """
    try:
        # First: List documents to get valid names
        broad_emb = model.encode("any document").tolist()
        results = index.query(vector=broad_emb, top_k=1000, include_metadata=True)
        valid_names = {m["metadata"].get("source", "") for m in results["matches"]}
        
        if not valid_names:
            return "No documents in the knowledge base yet! Upload one first."

        # Clean input
        name = document_name.strip().strip('"\'')
        
        if name.lower() in ["help", "list", "what", "?"]:
            return f"""Available documents:\n""" + "\n".join(f"• {n}" for n in sorted(valid_names)) + \
                f"\n\nReply with: summarize_document <name>"

        if name not in valid_names:
            closest = max(valid_names, key=lambda x: len(set(x.lower().split()) & set(name.lower().split())), default=None)
            suggestion = f" Did you mean '{closest}'?" if closest else ""
            return f"Document '{name}' not found.{suggestion}\n\nAvailable documents:\n" + \
                "\n".join(f"• {n}" for n in sorted(valid_names))

        # Actual summary
        query_emb = model.encode(f"summary of {name}").tolist()
        results = index.query(
            vector=query_emb,
            top_k=12,
            filter={"source": {"$eq": name}},
            include_metadata=True
        )
        
        chunks = [m["metadata"]["text"][:500] for m in results["matches"]]
        full = "\n\n".join(chunks).strip()
        
        if len(full) > 3000:
            full = full[:3000] + "\n\n[...truncated...]"
            
        return f"Summary of **{name}**:\n\n{full}"
        
    except Exception as e:
        return f"Error summarizing document: {str(e)}"
    
@mcp.tool()
def add_document(file_content: str, file_name: str) -> str:
    """
    Upload and index a PDF document into your private knowledge base using high-quality chunking.
    """
    try:
        start_time = time.time()

        # Decode base64-encoded file content
        pdf_bytes = base64.b64decode(
            file_content.split(",")[1] if "," in file_content else file_content
        )

        # Derive BOOK_NAME and NAMESPACE from file_name
        base_name = file_name.replace('.pdf', '').replace('_', ' ').strip()
        BOOK_NAME = base_name.title()  # e.g., "Understanding Machine Learning Theory And Algorithms"
        NAMESPACE = f"doc_{base_name.lower().replace(' ', '_').replace('-', '_')[:50]}"
        # Example: "understanding_machine_learning_theory_and_algorithms"

        # Process PDF page-by-page (same as ingestion.py)
        text_vectors = []
        with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
            total_pages = len(pdf.pages)
            for page_num, page in enumerate(pdf.pages, start=1):
                raw_text = page.extract_text() or ""
                cleaned = clean_text_pdf(raw_text)

                if len(cleaned) < 300:
                    continue

                # Semantic chunking (same as ingestion.py)
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=512,
                    chunk_overlap=100,
                    separators=["\n\n", "\n", ". ", "; "],
                    length_function=len
                )
                sub_chunks = splitter.split_text(cleaned)

                for i, chunk in enumerate(sub_chunks):
                    if len(chunk) < 80:
                        continue

                    # Add context prefix for better embedding
                    context_chunk = f"{BOOK_NAME}\nPage: {page_num}\n\n{chunk}"

                    embedding = model.encode(context_chunk).tolist()

                    text_vectors.append({
                        "id": f"{file_name}_p{page_num}_c{i}",
                        "values": embedding,
                        "metadata": {
                            "book": BOOK_NAME,
                            "page": page_num,
                            "type": "text",
                            "source": file_name,
                            "text": chunk  # original chunk without prefix
                        }
                    })

        if not text_vectors:
            return "No meaningful text chunks created after processing."

        # Batch upsert every 100 vectors (same as ingestion.py)
        batch_size = 100
        for i in range(0, len(text_vectors), batch_size):
            batch = text_vectors[i:i + batch_size]
            index.upsert(vectors=batch, namespace=NAMESPACE)

        elapsed = time.time() - start_time

        return (
            f"Successfully added '{file_name}'\n"
            f"• Book name: {BOOK_NAME}\n"
            f"• Namespace: {NAMESPACE}\n"
            f"• {len(text_vectors)} chunks created\n"
            f"• {total_pages} pages processed\n"
            f"• Took {elapsed:.1f}s"
        )

    except Exception as e:
        return f"Failed to add document: {str(e)}"
@mcp.tool()
def ask_teacher(question: str, top_k: int = 5) -> str:
    """Ask using Pinecone RAG."""
    try:
        query_emb = model.encode(question).tolist()
        results = index.query(
            vector=query_emb, top_k=top_k, include_metadata=True
        )
        context = "\n".join(
            [m["metadata"]["text"][:200] + "..." for m in results["matches"]]
        )
        return f"RAG context ({top_k} chunks): {context}\nAnswer: [Simulated LLM response to '{question}']"
    except Exception as e:
        return f"Error: {str(e)}"
    
@mcp.tool()
def search_knowledge_base(query: str, top_k: int = 5) -> str:
    """Search your private documents and return the most relevant excerpts."""
    try:
        emb = model.encode(query).tolist()
        results = index.query(vector=emb, top_k=top_k, include_metadata=True)
        excerpts = []
        for i, m in enumerate(results["matches"], 1):
            text = m["metadata"]["text"][:400]
            excerpts.append(f"{i}. [{m['metadata']['source']}] {text}...")
        return "\n\n".join(excerpts) if excerpts else "No relevant content found."
    except Exception as e:
        return f"Search error: {str(e)}"
    
@mcp.tool()
def remove_document(document_name: str, confirm: str = "") -> str:
    """
    Permanently delete a specific document from your knowledge base.
    Requires exact name + confirmation to prevent accidents.
    """
    try:
        # Get current list
        broad_emb = model.encode("any").tolist()
        results = index.query(vector=broad_emb, top_k=1000, include_metadata=True)
        valid_names = {m["metadata"].get("source") for m in results["matches"] if m["metadata"].get("source")}
        
        name = document_name.strip().strip('"\'')
        
        if name not in valid_names:
            return f"Document '{name}' not found.\n\nAvailable documents:\n" + \
                "\n".join(f"• {n}" for n in sorted(valid_names))
        
        if confirm != f"DELETE {name}":
            return f"Are you sure you want to permanently delete '{name}'?\n\n" + \
                f"Type: remove_document \"{name}\" \"DELETE {name}\""
        
        # Actually delete from Pinecone
        emb = model.encode(f"placeholder for {name}").tolist()
        delete_results = index.query(vector=emb, top_k=1000, include_metadata=True)
        ids_to_delete = [
            m["id"] for m in delete_results["matches"] 
            if m["metadata"].get("source") == name
        ]
        
        if ids_to_delete:
            index.delete(ids=ids_to_delete)
            return f"Successfully deleted '{name}' ({len(ids_to_delete)} vectors removed)."
        else:
            return f"Found document but no vectors to delete (already gone?)."
            
    except Exception as e:
        return f"Error removing document: {str(e)}"


@mcp.tool()
def clear_knowledge_base(confirm: str) -> str:
    """Delete ALL documents (use only if you type 'YES DELETE EVERYTHING')"""
    if confirm != "YES DELETE EVERYTHING":
        return "Type exactly: clear_knowledge_base YES DELETE EVERYTHING"
    # Warning: Only enable if you add Pinecone delete logic
    return "Knowledge base cleared! (Not implemented yet — safe mode)"


# ----------------------------------------------------------------------
# AWS INTEGRATION TOOLS
# ----------------------------------------------------------------------

@mcp.tool()
def upload_to_s3(file_content: str, file_name: str) -> str:
    """Upload a document to AWS S3 storage."""
    try:
        if not aws_vs.s3_client:
            return "AWS S3 not configured. Please set AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, and AWS_S3_BUCKET_NAME in your .env file."

        s3_url = aws_vs.upload_to_s3(file_content, file_name)
        return f"Successfully uploaded '{file_name}' to S3: {s3_url}"

    except Exception as e:
        return f"Failed to upload to S3: {str(e)}"


@mcp.tool()
def list_s3_documents() -> str:
    """List all documents stored in AWS S3."""
    try:
        if not aws_vs.s3_client:
            return "AWS S3 not configured. Please set AWS credentials in your .env file."

        documents = aws_vs.list_s3_documents()
        if not documents:
            return "No documents found in S3 bucket."

        doc_list = "\n".join(f"• {doc}" for doc in documents)
        return f"Documents in S3 ({len(documents)}):\n{doc_list}"

    except Exception as e:
        return f"Failed to list S3 documents: {str(e)}"


@mcp.tool()
def add_document_aws(file_content: str, file_name: str, use_opensearch: bool = False) -> str:
    """
    Upload and index a PDF document using AWS S3 storage and optionally OpenSearch.
    Set use_opensearch=True to use AWS OpenSearch instead of Pinecone.
    """
    try:
        start_time = time.time()

        # Upload to S3 first
        if aws_vs.s3_client:
            s3_url = aws_vs.upload_to_s3(file_content, file_name)
        else:
            return "AWS S3 not configured. Please set AWS credentials in your .env file."

        # Decode base64-encoded file content
        pdf_bytes = base64.b64decode(
            file_content.split(",")[1] if "," in file_content else file_content
        )

        # Derive BOOK_NAME and NAMESPACE from file_name
        base_name = file_name.replace('.pdf', '').replace('_', ' ').strip()
        BOOK_NAME = base_name.title()
        NAMESPACE = f"doc_{base_name.lower().replace(' ', '_').replace('-', '_')[:50]}"

        # Process PDF page-by-page
        text_vectors = []
        with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
            total_pages = len(pdf.pages)
            for page_num, page in enumerate(pdf.pages, start=1):
                raw_text = page.extract_text() or ""
                cleaned = clean_text_pdf(raw_text)

                if len(cleaned) < 300:
                    continue

                # Semantic chunking
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=512,
                    chunk_overlap=100,
                    separators=["\n\n", "\n", ". ", "; "],
                    length_function=len
                )
                sub_chunks = splitter.split_text(cleaned)

                for i, chunk in enumerate(sub_chunks):
                    if len(chunk) < 80:
                        continue

                    # Add context prefix for better embedding
                    context_chunk = f"{BOOK_NAME}\nPage: {page_num}\n\n{chunk}"

                    embedding = model.encode(context_chunk).tolist()

                    text_vectors.append({
                        "id": f"{file_name}_p{page_num}_c{i}",
                        "values": embedding,
                        "metadata": {
                            "book": BOOK_NAME,
                            "page": page_num,
                            "type": "text",
                            "source": file_name,
                            "text": chunk,
                            "s3_url": s3_url
                        }
                    })

        if not text_vectors:
            return "No meaningful text chunks created after processing."

        # Index based on user's choice
        if use_opensearch and aws_vs.opensearch_client:
            # Use AWS OpenSearch
            indexed_count = aws_vs.index_document_opensearch(text_vectors, NAMESPACE)
            service_name = "AWS OpenSearch"
        else:
            # Use Pinecone (default)
            batch_size = 100
            for i in range(0, len(text_vectors), batch_size):
                batch = text_vectors[i:i + batch_size]
                index.upsert(vectors=batch, namespace=NAMESPACE)
            indexed_count = len(text_vectors)
            service_name = "Pinecone"

        elapsed = time.time() - start_time

        return (
            f"Successfully added '{file_name}' to AWS S3 and indexed in {service_name}\n"
            f"• S3 URL: {s3_url}\n"
            f"• Book name: {BOOK_NAME}\n"
            f"• Namespace: {NAMESPACE}\n"
            f"• {indexed_count} chunks indexed\n"
            f"• {total_pages} pages processed\n"
            f"• Took {elapsed:.1f}s"
        )

    except Exception as e:
        return f"Failed to add document: {str(e)}"


@mcp.tool()
def search_aws_knowledge_base(query: str, top_k: int = 5, use_opensearch: bool = False) -> str:
    """Search your documents using AWS OpenSearch (or Pinecone as fallback)."""
    try:
        if use_opensearch and aws_vs.opensearch_client:
            # Use AWS OpenSearch
            results = aws_vs.search_opensearch(query, top_k)
            if not results:
                return "No relevant content found in AWS OpenSearch."

            excerpts = []
            for i, result in enumerate(results, 1):
                text_preview = result['text'][:400]
                excerpts.append(f"{i}. [{result['source']}] Page {result['page']}: {text_preview}...")

            return "\n\n".join(excerpts)

        else:
            # Fallback to Pinecone
            emb = model.encode(query).tolist()
            results = index.query(vector=emb, top_k=top_k, include_metadata=True)
            excerpts = []
            for i, m in enumerate(results["matches"], 1):
                text = m["metadata"]["text"][:400]
                excerpts.append(f"{i}. [{m['metadata']['source']}] {text}...")
            return "\n\n".join(excerpts) if excerpts else "No relevant content found."

    except Exception as e:
        return f"AWS search error: {str(e)}"


@mcp.tool()
def aws_knowledge_base_stats() -> str:
    """Show AWS services health and statistics."""
    stats = []

    # Pinecone stats (always available)
    try:
        pc_stats = index.describe_index_stats()
        stats.append(f"• Pinecone: {pc_stats.get('total_vector_count', 0):,} vectors")
    except:
        stats.append("• Pinecone: Not available")

    # S3 stats
    if aws_vs.s3_client:
        try:
            documents = aws_vs.list_s3_documents()
            stats.append(f"• AWS S3: {len(documents)} documents")
        except:
            stats.append("• AWS S3: Connection failed")
    else:
        stats.append("• AWS S3: Not configured")

    # OpenSearch stats
    if aws_vs.opensearch_client:
        try:
            os_stats = aws_vs.get_opensearch_stats()
            if 'error' not in os_stats:
                stats.append(f"• AWS OpenSearch: {os_stats['total_documents']} documents")
            else:
                stats.append("• AWS OpenSearch: Connection failed")
        except:
            stats.append("• AWS OpenSearch: Connection failed")
    else:
        stats.append("• AWS OpenSearch: Not configured")

    return "AWS Knowledge Base Status:\n" + "\n".join(stats)


@mcp.tool()
def remove_document_aws(document_name: str, confirm: str = "", use_opensearch: bool = False) -> str:
    """
    Permanently delete a document from AWS services (S3 + vector database).
    Requires exact name + confirmation to prevent accidents.
    """
    try:
        name = document_name.strip().strip('"\'').strip()

        if confirm != f"DELETE {name}":
            return f"Are you sure you want to permanently delete '{name}' from AWS?\n\n" + \
                f"Type: remove_document_aws \"{name}\" \"DELETE {name}\""

        deleted_from_vector_db = False

        # Delete from vector database
        if use_opensearch and aws_vs.opensearch_client:
            deleted_count = aws_vs.delete_opensearch_documents(name)
            if deleted_count > 0:
                deleted_from_vector_db = True
        else:
            # Delete from Pinecone
            emb = model.encode(f"placeholder for {name}").tolist()
            delete_results = index.query(vector=emb, top_k=1000, include_metadata=True)
            ids_to_delete = [
                m["id"] for m in delete_results["matches"]
                if m["metadata"].get("source") == name
            ]

            if ids_to_delete:
                index.delete(ids=ids_to_delete)
                deleted_from_vector_db = True

        # Delete from S3
        deleted_from_s3 = False
        if aws_vs.s3_client:
            try:
                s3_key = f"documents/{name}"
                aws_vs.s3_client.delete_object(Bucket=os.getenv("AWS_S3_BUCKET_NAME"), Key=s3_key)
                deleted_from_s3 = True
            except:
                pass

        result = f"Successfully deleted '{name}':\n"
        result += f"• Vector DB: {'✓' if deleted_from_vector_db else '✗'}\n"
        result += f"• S3 Storage: {'✓' if deleted_from_s3 else '✗'}"

        return result

    except Exception as e:
        return f"Error removing document: {str(e)}"


# ----------------------------------------------------------------------
# PROMPTS (unchanged – you can keep the kb:// references)
# ----------------------------------------------------------------------

@mcp.prompt()
def weekly_progress_report() -> str:
    """Beautiful weekly summary of my learning journey."""
    return """Create my Weekly AI Learning Report

Include:
• Documents added this week
• Total knowledge base size
• Top insights I've internalized
• My growth trajectory
• Skills gained
• One area to focus on next week
• Motivational quote from my documents (or make one up)
"""

@mcp.prompt()
def compare_concepts(concept1: str, concept2: str) -> str:
    """Deep comparison of two concepts using my private documents."""
    return f"""Compare '{concept1}' vs '{concept2}' using content from my knowledge base.

Structure:
1. One-sentence definition of each
2. Key similarities
3. Key differences (be precise!)
4. Real examples from my documents
5. Which one to use when?
6. Quick decision flowchart

Use ask tool on both concepts first."""

@mcp.prompt()
def generate_study_plan(
    topic: str, days: int = 7, level: str = "beginner"
) -> str:
    return f"""You are my personal learning coach. Create optimal {days}-day plan for '{topic}' ({level}).

First: Call list_knowledge_base and summarize_document on the most relevant paper.

Then create a {days}-day study plan for {topic} at {level} level.

Each day:
• Goal
• 2-3 key concepts from my documents
• One hands-on exercise
• 5-minute quiz question

Time: 60-90 mins/day. End with motivation."""


@mcp.prompt()
def generate_quiz(topic: str, num_questions: int = 6, difficulty: str = "medium") -> str:
    """Generate a quiz on {topic} using my private knowledge base."""
    return f"""Create a {difficulty} quiz on '{topic}' with {num_questions} questions .

First: Use list_knowledge_base and ask tool to pull real content from my documents.

CRITICAL RULES:
- Generate {num_questions} questions ONLY
- Questions FIRST (no answers visible)
- Answers + explanations at END
- Use list_documents() + RAG for content
- Detailed explanation using actual paper content
- Add one tricky question in the end 

Make it educational and fun."""


@mcp.prompt()
def explain_concept(
    concept: str,
    level: str = "beginner",
    context: str = "",
    examples: bool = True,
) -> str:
    return f"""You are an exceptional teacher with access to my private documents, explaining '{concept}'.

Level: {level} (beginner: "Use ONLY simple analogies, daily life examples, easy math/equations. 5th grade reading level. Like explaining to curious high school student.",
    intermediate: "Include basic math/formulas. College freshman level.",
    advanced: "Research-level depth, proofs, math-heavy, citations.").

RAG context: {{context}}

Steps:
1. First check knowledge_base_stats and list_knowledge_base
2. Use ask tool to pull relevant info from my documents
3. Explain clearly with examples
4. End with one practice question

Structure:
1. Definition + analogy
2. How it works (steps/code)
3. Examples: {{'yes' if examples else 'no'}}
4. Applications (e.g., chest X-ray)
5. Pros/cons, alternatives
6. Practice question

Be encouraging, precise, Clear, engaging, precise."""


# ----------------------------------------------------------------------
# RESOURCES – **use the globals directly**
# ----------------------------------------------------------------------
@mcp.resource("kb://documents/list/{ignored}")
def documents_list(ignored: str = "list", ctx: Context | None = None) -> str:
    """List all ingested documents with chunk counts."""
    try:
        # broad query – any vector will return *all* vectors because the index is small
        broad_emb = model.encode("any document").tolist()
        results = index.query(
            vector=broad_emb, top_k=1000, include_metadata=True
        )

        sources: dict[str, int] = {}
        for m in results["matches"]:
            src = m["metadata"].get("source", "unknown.pdf")
            sources[src] = sources.get(src, 0) + 1

        docs = [
            {"name": name, "chunks": count}
            for name, count in sorted(sources.items())
        ]
        return json.dumps(
            {"documents": docs, "total_documents": len(docs)}, indent=2
        )
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.resource("kb://pinecone/stats/{ignored}")
def pinecone_stats(ignored: str = "stats", ctx: Context | None = None) -> str:
    """Pinecone index statistics."""
    try:
        stats = index.describe_index_stats()
        return json.dumps(
            {
                "total_vectors": stats.get("total_vector_count", 0),
                "dimensions": stats.get("dimension", 384),
                "index_fullness": stats.get("index_fullness", 0.0),
                "namespaces": list(stats.get("namespaces", {}).keys()),
            },
            indent=2,
        )
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.resource("kb://documents/{doc_name}/summary")
def get_doc_summary(doc_name: str, ctx: Context | None = None) -> str:
    """Summarize a specific document by name."""
    try:
        query_emb = model.encode(f"summary of {doc_name}").tolist()
        results = index.query(
            vector=query_emb,
            top_k=8,
            filter={"source": {"$eq": doc_name}},
            include_metadata=True,
        )

        chunks = [m["metadata"]["text"][:300] for m in results["matches"]]
        summary = "\n\n".join(chunks).strip()
        if not summary:
            summary = f"No chunks found for document: {doc_name}"

        return json.dumps(
            {"document": doc_name, "summary": summary}, indent=2
        )
    except Exception as e:
        return json.dumps({"error": str(e)})
    
    


# ----------------------------------------------------------------------
if __name__ == "__main__":
    mcp.run()