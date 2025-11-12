from typing import List
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Pinecone as LC_Pinecone
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from pinecone import Pinecone as PineconeClient, ServerlessSpec
from app.config import settings
import os

# Initialize embeddings and LLM
embeddings = OpenAIEmbeddings(api_key=settings.OPENAI_API_KEY)
llm = ChatOpenAI(model=settings.OPENAI_MODEL, temperature=0.3, api_key=settings.OPENAI_API_KEY)

# Initialize Pinecone vector store
pc = PineconeClient(api_key=settings.PINECONE_API_KEY)
index_name = settings.PINECONE_INDEX
if not index_name:
    raise RuntimeError("PINECONE_INDEX is not configured")

# Ensure index exists (Pinecone v3 requires ServerlessSpec for creation)
try:
    pc.describe_index(name=index_name)
except Exception:
    pc.create_index(
        name=index_name,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region=settings.PINECONE_REGION or "us-east-1")
    )

# Initialize LangChain Pinecone VectorStore from existing index
vectorstore = LC_Pinecone.from_existing_index(index_name=index_name, embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

def rag_ingest_text(content: str):
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    docs = [Document(page_content=chunk) for chunk in splitter.split_text(content)]
    # Use from_documents for initial add; for repeated adds, use add_documents
    vectorstore.add_documents(docs)
    return len(docs)

def rag_chat(query: str) -> str:
    context_docs = retriever.get_relevant_documents(query)
    context = "\n\n".join(doc.page_content for doc in context_docs)
    prompt = f"Use the following context to answer accurately.\n\nContext:\n{context}\n\nQuestion: {query}"
    response = llm.invoke(prompt)
    return response.content


