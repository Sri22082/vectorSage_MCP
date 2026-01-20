import os
import re
from io import BytesIO
from dotenv import load_dotenv
import pdfplumber
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# =========================
# 1. ENV + MODELS
# =========================
load_dotenv()

PINECONE_INDEX = os.getenv("PINECONE_INDEX_NAME")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE")

BOOK_NAME = os.getenv("BOOK_NAME")
FILE_PATH = os.getenv("FILE_PATH")

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index(PINECONE_INDEX)

embed_model = SentenceTransformer("BAAI/bge-large-en-v1.5")

# =========================
# 2. CLEANING FUNCTION
# =========================
def clean_text(text: str) -> str:
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^Page \d+', '', text, flags=re.MULTILINE | re.IGNORECASE)
    text = re.sub(r'(\w+)-\n\s*(\w+)', r'\1\2', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'[©®™•※★]', '', text)
    return text.strip()

# =========================
# 3. SEMANTIC SUB-CHUNKER
# =========================
semantic_splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,        #  key change
    chunk_overlap=100,
    separators=["\n\n", "\n", ". ", "; "],
    length_function=len
)

# =========================
# 4. INGESTION
# =========================
text_vectors = []

with open(FILE_PATH, "rb") as f:
    pdf_bytes = f.read()

with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
    total_pages = len(pdf.pages)
    print(f" Pages found: {total_pages}")

    for page_num, page in enumerate(pdf.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = clean_text(raw_text)

        if len(cleaned) < 300:
            continue

        sub_chunks = semantic_splitter.split_text(cleaned)

        for i, chunk in enumerate(sub_chunks):
            if len(chunk) < 80:
                continue

            context_chunk = (
                f"{BOOK_NAME}\n"
                f"Page: {page_num}\n\n"
                f"{chunk}"
            )

            embedding = embed_model.encode(context_chunk).tolist()

            text_vectors.append({
                "id": f"p{page_num}_c{i}",
                "values": embedding,
                "metadata": {
                    "book": BOOK_NAME,
                    "page": page_num,
                    "type": "text",
                    "text": chunk
                }
            })

        # Batch upsert every 100 vectors
        if len(text_vectors) >= 100:
            index.upsert(vectors=text_vectors, namespace=PINECONE_NAMESPACE)
            print(f"Upserted {len(text_vectors)} vectors")
            text_vectors = []

# Final upsert
if text_vectors:
    index.upsert(vectors=text_vectors, namespace=PINECONE_NAMESPACE)
    print(f"Final upsert {len(text_vectors)} vectors")

print(" INGESTION COMPLETE")
