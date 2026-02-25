import os
from dotenv import load_dotenv

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.document_loaders import PyPDFLoader
from langchain_nvidia_ai_endpoints import ChatNVIDIA

load_dotenv()

# ----------------------------
# CREATE VECTOR STORE
# ----------------------------

def create_vector_store(pdf_files):

    all_texts = []
    all_metadatas = []

    for file in pdf_files:
        loader = PyPDFLoader(file)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100
        )

        docs = splitter.split_documents(documents)

        for doc in docs:
            content = doc.page_content.strip()
            if content:
                all_texts.append(content)
                all_metadatas.append({
                    "source": file
                })

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_texts(
        texts=all_texts,
        embedding=embeddings,
        metadatas=all_metadatas
    )

    vectorstore.save_local("vectorstore")


# ----------------------------
# LOAD VECTOR STORE
# ----------------------------

def load_vector_store():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )


# ----------------------------
# GET ANSWER
# ----------------------------

def get_answer(query):

    vectorstore = load_vector_store()

    docs = vectorstore.similarity_search(query, k=5)

    context = "\n\n".join(
        [f"Resume: {doc.metadata['source']}\n{doc.page_content}" for doc in docs]
    )

    llm = ChatNVIDIA(
        model="meta/llama3-8b-instruct",
        temperature=0.2,
        max_tokens=700
    )

    prompt = f"""
    You are an AI Resume Screening Assistant for HR.

    Use ONLY the resume data provided below.
    If answer is not available, say:
    "Information not found in uploaded resumes."

    Provide structured, professional responses.

    Resume Data:
    {context}

    HR Query:
    {query}
    """

    response = llm.invoke(prompt)
    return response.content