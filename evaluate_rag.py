# =========================
# 1. Imports & env
# =========================
import os
import pandas as pd
from dotenv import load_dotenv
from datasets import Dataset
from sklearn.metrics.pairwise import cosine_similarity
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from langchain_openai import ChatOpenAI

from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()


# =========================
# 2. VARIABLES YOU MUST SET
# =========================

# ---- PATH ----
TESTSET_CSV_PATH = os.getenv("TESTSET_CSV_PATH")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE")
TOP_K = int(os.getenv("TOP_K", "15"))

# ---- MODELS ----
EMBEDDING_MODEL_NAME = "BAAI/bge-large-en-v1.5"
LLM_MODEL_NAME = "gpt-4o-mini"


# =========================
# 3. Initialize models
# =========================

# Query embedding model (same as ingestion)
embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

# LLM (used both for answering + RAGAS judging)
llm = ChatOpenAI(model=LLM_MODEL_NAME, temperature=0)
ragas_llm = LangchainLLMWrapper(llm)

# RAGAS embeddings (for metrics)
hf_embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
ragas_embeddings = LangchainEmbeddingsWrapper(hf_embeddings)


# =========================
# 4. Pinecone connection
# =========================
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index(PINECONE_INDEX_NAME)


#==========================
# HYDE(improvement 1 - improve recall)
#==========================
def generate_hypothetical_answer(question: str) -> str:
    prompt = f"""
    You are writing a paragraph for an AI textbook.
    Answer the question using formal terminology, definitions,
    and domain-specific language typically found in textbooks.
    Do NOT give a high-level summary.
    Write it as if it appears verbatim in a chapter.

    Question:
    {question}
    """
    return llm.invoke(prompt).content






# =========================
# 5. RAG function (VectorSage)
# =========================
def rag_function(question: str):
    # ---- Retrieve ----
    hyde_answer = generate_hypothetical_answer(question)
    q_emb = embed_model.encode(hyde_answer).tolist()

    res = index.query(
        vector=q_emb,
        top_k=TOP_K,
        namespace=PINECONE_NAMESPACE,
        include_metadata=True
    )

    contexts = [m["metadata"]["text"] for m in res["matches"]]


    # ---- Generate ----
    prompt = f"""
    You are an AI assistant answering questions using the provided context.

    Rules (follow ALL):
    - Use ONLY the information explicitly present in the context.
    - Do NOT add outside knowledge or assumptions.
    - If the context provides partial information, answer using what is available and clearly state any limitations.
    - Only say "I don't have sufficient information" if the context is completely unrelated to the question.
    - Prefer concise explanations using clear sentences or bullet points.
    - Do NOT refuse to answer if some relevant information is present.

    Context:
    {chr(10).join(contexts)}

    Question:
    {question}
    """


    answer = llm.invoke(prompt).content
    return answer, contexts




# =========================
# 6. Load test set
# =========================
df = pd.read_csv(TESTSET_CSV_PATH)

questions, answers, contexts, ground_truths = [], [], [], []


# =========================
# 7. Run RAG on test set
# =========================
for row in df.itertuples():
    q = row.user_input
    gt = row.reference

    ans, ctx = rag_function(q)

    questions.append(q)
    answers.append(ans)
    contexts.append(ctx)
    ground_truths.append(gt)


# =========================
# 8. RAGAS evaluation
# =========================
ragas_dataset = Dataset.from_dict({
    "question": questions,
    "answer": answers,
    "contexts": contexts,
    "ground_truth": ground_truths,
})

results = evaluate(
    ragas_dataset,
    metrics=[
        context_precision,
        context_recall,
        faithfulness,
        answer_relevancy
    ],
    llm=ragas_llm,
    embeddings=ragas_embeddings
)

print("\n RAG RESULTS : ")
print(results)
