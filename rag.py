from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PDFPlumberLoader


import os
from dotenv import load_dotenv

load_dotenv()

class SimpleRAG:
    def __init__(self, auto_load_pdf: str = None):  
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"}
        )
        self.vectorstore = None
        self.llm = ChatGroq(
            model="llama-3.1-8b-instant",
            groq_api_key=os.getenv("GROQ_API_KEY")
        )
        
        #  Auto-load PDF if provided
        if auto_load_pdf and os.path.exists(auto_load_pdf):
            print(f"🔄 Auto-loading PDF: {auto_load_pdf}")
            self.load_pdf(auto_load_pdf)
    
    def load_pdf(self, file_path: str):
        """Load PDF and create vector store (SAFE)"""
        
        loader = PDFPlumberLoader(file_path)
        documents = loader.load()
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        chunks = splitter.split_documents(documents)
        
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory="./chroma_db"
        )
        
        return f"Loaded {len(chunks)} chunks from PDF"
    
    def query(self, question: str) -> str:
        """Query the RAG system"""
        if not self.vectorstore:
            return " No documents loaded. Please upload a PDF first."
        
        docs = self.vectorstore.similarity_search(question, k=3)
        context = "\n\n".join([doc.page_content for doc in docs])
        
        prompt = f"""Based on the following context, answer the question.

Context:
{context}

Question: {question}

Answer:"""
        
        response = self.llm.invoke(prompt)
        return response.content