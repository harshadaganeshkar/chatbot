import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(page_title="C++ Chatbot", page_icon="🤖")

st.title("🤖 C++ Chatbot")
st.write("Ask any question related to C++.")

# -------------------------------
# Load Document
# -------------------------------
loader = TextLoader("cppTextData.txt", encoding="utf-8")
documents = loader.load()

# -------------------------------
# Split Text
# -------------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20
)

docs = text_splitter.split_documents(documents)

# -------------------------------
# Embedding Model
# -------------------------------
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -------------------------------
# Create Vector Database
# -------------------------------
db = FAISS.from_documents(docs, embedding)

# -------------------------------
# User Input
# -------------------------------
query = st.text_input("Ask a C++ Question")

# -------------------------------
# Search
# -------------------------------
if st.button("Search"):

    if query.strip() == "":
        st.warning("Please enter a question.")
    else:

        results = db.similarity_search(query, k=3)

        st.subheader("Relevant Answer")

        for i, doc in enumerate(results, start=1):
            st.markdown(f"### Result {i}")
            st.write(doc.page_content)
            st.divider()