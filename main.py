import os
import re
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

# LangChain imports
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import ChatPromptTemplate
html_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are an assistant that returns answers in clean, structured HTML only. "
     "Use <p>, <h3>, <ol>, <ul>, <li>, <strong>, <em>. Never use Markdown."),
    
    ("human",
     "Use the following context to answer the question:\n\n"
     "<context>\n{context}\n</context>\n\n"
     "Question: {question}\n\n"
     "Return ONLY HTML.")
])
# Middleware
from fastapi.middleware.cors import CORSMiddleware

# -------------------------------------------
# 1. INITIALIZE FASTAPI (ONLY ONCE)
# -------------------------------------------
app = FastAPI(
    title="RAG API with Google Gemini",
    description="An API to ask questions to our document knowledge base."
)

# CORS (Enable for development; restrict in prod)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------------------
# 2. LOAD ENVIRONMENT & SETUP MODELS
# -------------------------------------------
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
vector_db_path = os.getenv("vector_db_path")
collection_name = "document_collection"

# LLM

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.0,
    
)

print("Loading Embedding Model...")
embedding = HuggingFaceEmbeddings()

print("Connecting to Vector Store...")
vector_store = Chroma(
    collection_name=collection_name,
    embedding_function=embedding,
    persist_directory=vector_db_path
)

print("Creating Retriever...")
retriever = vector_store.as_retriever()

print("Creating QA Chain...")
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={"prompt": html_prompt}
)

print("\n--- RAG API Ready ---\n")

# -------------------------------------------
# 3. MODELS FOR REQUEST/RESPONSE
# -------------------------------------------
class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    query: str
    answer: str

# -------------------------------------------
# 4. API ENDPOINT
# -------------------------------------------
@app.post("/ask", response_model=QueryResponse)
def ask_question(request: QueryRequest):

    print(f"Received Query: {request.query}")

    response = qa_chain.invoke({"query": request.query})

    raw_answer = response["result"]

    # -------- CLEANING LOGIC ----------
    clean = raw_answer

    # 1. Preserve numbered lists like "1.", "2)"
    clean = re.sub(r'\*\*(.*?)\*\*', r'\1', clean)       # Remove **bold**
    clean = re.sub(r'[_`#]', '', clean)                 # Remove extra markdown symbols (but keep *, -)
    clean = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', clean)    # Remove markdown links

    # 2. Do NOT remove "-" or "*" completely because they are bullets
    #    Only remove bullets if they have no text
    clean = re.sub(r'^\s*[\-\*]\s*\n', '', clean, flags=re.MULTILINE)

    # 3. Normalize multiple blank lines but KEEP line breaks
    clean = re.sub(r'\n{3,}', '\n\n', clean)

    # 4. Remove leading/trailing whitespace in each line
    clean = "\n".join(line.strip() for line in clean.splitlines())

    # 5. Remove the "According to..." prefix
    clean = re.sub(r'^According to.*?document,?\s*', '', clean, flags=re.IGNORECASE)

    clean = clean.strip()


    return {
        "query": request.query,
        "answer": clean
    }

@app.get("/")
def read_root():
    return {"message": "Welcome to the RAG API. Go to /docs to test the endpoint."}
