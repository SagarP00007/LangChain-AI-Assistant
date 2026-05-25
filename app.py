import streamlit as st
from dotenv import load_dotenv
import os

from openai import OpenAI

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

load_dotenv()
client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY")
    )
print(os.getenv("GOOGLE_API_KEY"))

st.title("PDF Chatbot")

uploaded_file = st.file_uploader(
        "Upload PDF",
        type="pdf"
    )

user_question = st.text_input(
        "Ask a question from PDF"
    )
if uploaded_file:

    with open("data/temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("PDF Uploaded Successfully")
    
    loader = PyPDFLoader("data/temp.pdf")

    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    st.write("Embeddings Model Loaded")
    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    st.write("FAISS Vector Store Created")

if user_question:

    context = ""

    if uploaded_file:

        docs = vector_store.similarity_search_with_score(
            user_question,
            k=3
        )

        relevant_docs = []

        for doc, score in docs:

            if score < 1.0:
                relevant_docs.append(doc)

        context = "\n\n".join(
            [doc.page_content for doc in relevant_docs]
        )

    if context.strip():
        source = "PDF"

        final_prompt = f"""
        Answer using the PDF context below.

        Context:
        {context}

        Question:
        {user_question}
        """

    else:
        source = "AI Knowledge"

        final_prompt = user_question

    with st.spinner("Generating Answer..."):

        response = client.chat.completions.create(
            model="openai/gpt-3.5-turbo",
            messages=[
                {
                    "role": "user",
                    "content": final_prompt
                }
            ]
        )

        answer = response.choices[0].message.content

        st.subheader("Answer")
        st.write("Source:", source)

        st.write(answer)