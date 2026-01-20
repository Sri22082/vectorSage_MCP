from ragas.testset import TestsetGenerator
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from datasets import Dataset
from langchain_community.document_loaders import PyPDFLoader, PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
import os
load_dotenv()


PDF_PATH = os.getenv("BOOK_PDF")
loader = PyPDFLoader(PDF_PATH)
doc = loader.load() 


splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=100,
    # separators=["\n\n", "\n## ", "\n### ", "\n", ". ", " "]
)

chunk = splitter.split_documents(doc)


llm = ChatOpenAI(
    model="gpt-4o-mini", 
    temperature=0
)
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

ragas_llm = LangchainLLMWrapper(llm)
ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)

generator = TestsetGenerator(llm = ragas_llm, embedding_model=ragas_embeddings)

testset = generator.generate_with_langchain_docs(documents=chunk, testset_size=100, raise_exceptions=False)

testset_df = testset.to_pandas()
print(testset_df.head())

testset_df.to_csv("testset.csv", index=False)
