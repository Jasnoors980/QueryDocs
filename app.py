import os, re, io
import shutil
import logging
import subprocess
from PIL import Image
import streamlit as st
# -------------------------------
import pymupdf4llm
from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
# -------------------------------
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma 
from langchain.schema import Document 
# -------------------------------
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import simpleSplit
# -------------------------------
from rag import RAGSystem
from md_convertor import Convert2Markdown

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# Set up logging
logger = logging.getLogger(__name__)
logger.info(f"Streamlit app is running")

# THE DEFAULT MODEL (Option A)
DEFAULT_MODEL = "llama3.1:latest"


#############################################
# PDF CHAT EXPORT
#############################################
def generate_pdf():
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter

    y = height - 40
    max_width = width - 80

    c.setFont("Helvetica-Bold", 16)
    header_text = "Conversation History"
    text_width = c.stringWidth(header_text, "Helvetica-Bold", 16)
    c.drawString((width - text_width) / 2, height - 40, header_text)

    y -= 30
    c.setFont("Helvetica", 12)

    for msg in st.session_state.messages:
        role = "User" if msg["role"] == "user" else "Assistant"
        text = f"{role}: {msg['content']}"

        if msg["role"] == "user":
            y -= 10
            c.setStrokeColorRGB(0, 0, 0)
            c.line(40, y, width - 40, y)
            y -= 20  

        wrapped_lines = simpleSplit(text, c._fontname, c._fontsize, max_width)

        for line in wrapped_lines:
            c.drawString(40, y, line)
            y -= 20
            
            if y < 40:
                c.showPage()
                c.setFont("Helvetica", 12)
                y = height - 40

    c.save()
    buffer.seek(0)
    return buffer


#############################################
# CLEAN THINK TAGS FROM LLM OUTPUT
#############################################
def remove_tags(text):
    return re.sub(r"^.*?</think>", "", text, flags=re.DOTALL).strip()


#############################################
# Streamlit UI Setup
#############################################
image2 = Image.open('imgs/Logo.png')
st.set_page_config(page_title="QueryDocs", page_icon=image2)

st.subheader("💬 Chat with PDF :")

with st.sidebar:
    st.header("💬 QueryDocs")
    image = Image.open('imgs/Logo.png')
    st.image(image)

    # File uploader for PDF
    pdf = st.file_uploader("Upload your PDF", type="pdf")


# Initialize session state variables
if 'processing_complete' not in st.session_state:
    st.session_state.processing_complete = False

if 'pdf_name' not in st.session_state:
    st.session_state.pdf_name = None


#############################################
# SIDEBAR CONTROLS
#############################################
with st.sidebar:

    chunk_size = st.number_input('chunk size :', min_value=128, max_value=2560, value=512, step=128)

    if pdf is not None:
        new_pdf_name = os.path.splitext(pdf.name)[0]
        
        if st.session_state.pdf_name != new_pdf_name:
            st.session_state.pdf_name = new_pdf_name
            st.session_state.processing_complete = False

            rag_system2 = RAGSystem(collection_name="pdf_content")
            rag_system2.delete_collection()
            st.success("Previous chat cleared. Start a new chat.")

    if pdf is not None and not st.session_state.processing_complete:
        markdown_path = f"./tmp/{st.session_state.pdf_name}.md"

        processing_mode = st.radio("Choose processing mode:", ("Simple Processing", "Advanced Processing"))
        start_button = st.button("Start Processing")

        if start_button:
            st.session_state.processing_complete = True
            st.session_state.processing_mode = processing_mode

            text = ""

            # Reset tmp folder
            if os.path.exists("./tmp"):
                shutil.rmtree("./tmp")
            os.makedirs("./tmp", exist_ok=True)

            pdf_path = f"./tmp/{pdf.name}"

            with open(pdf_path, "wb") as f:
                f.write(pdf.getbuffer())

            with st.spinner("Processing PDF..."):
                if processing_mode == "Simple Processing":
                    text = pymupdf4llm.to_markdown(pdf_path)

                elif processing_mode == "Advanced Processing":
                    artifact_dict = create_model_dict()
                    converter = PdfConverter(artifact_dict=artifact_dict)
                    convert2md = Convert2Markdown()
                    convert2md.pdf_to_markdown(converter, pdf_path, "./tmp/")
                    text = convert2md._load_file(markdown_path)

            text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=100)
            chunks = text_splitter.split_text(text)

            documents = [Document(page_content=chunk) for chunk in chunks]

            with st.spinner("Generating embeddings..."):
                vector_db = Chroma.from_documents(
                    documents=documents,
                    embedding=OllamaEmbeddings(model="nomic-embed-text:latest"),
                    collection_name="pdf_content",
                    persist_directory="./PDF_ChromaDB",
                )

            st.success("Processing Complete!")

    # REMOVE MODEL DROPDOWN COMPLETELY
    selected_model = DEFAULT_MODEL

    # Number of retrieved docs
    n_results = st.slider("Number of retrieved documents", 1, 15, 5)

    if st.button("Download Chat as PDF"):
        pdf_buffer = generate_pdf()
        st.download_button(
            label="Download",
            data=pdf_buffer,
            file_name="chat_history.pdf",
            mime="application/pdf"
        )
    
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()
        
    with st.expander("PDF Processing Methods"):
        st.info("""
##### There are 2 methods to process PDF:
- **Simple Processing** – Fast, uses direct text extraction.
- **Advanced Processing** – OCR + Markdown conversion. Useful for complex PDFs.
""")


#############################################
# RAG SYSTEM INIT
#############################################
rag_system = RAGSystem(collection_name="pdf_content", db_path="PDF_ChromaDB", n_results=n_results)


#############################################
# CHAT HISTORY
#############################################
if "messages" not in st.session_state:
    st.session_state.messages = []

if "max_messages" not in st.session_state:
    st.session_state.max_messages = 50

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

st.markdown("----")

#############################################
# CHAT INPUT
#############################################
if len(st.session_state.messages) >= st.session_state.max_messages:
    st.info("Max messages reached. Please clear chat.")
else:
    if query := st.chat_input("Ask me ..."):
        if pdf is None or st.session_state.processing_complete != True:
            st.error("Please upload and process a PDF first.")
        else:
            st.session_state.messages.append({"role": "user", "content": query})

            with st.chat_message("user"):
                st.markdown(query)

            with st.chat_message("assistant"):
                try:
                    with st.spinner("Thinking..."):
                        llm_response, time, docs_nbrs, in_tok, out_tok = rag_system.generate_response(
                            query.strip(), selected_model)

                        clean_text = remove_tags(llm_response)

                        # REMOVE LLM METADATA LINE
                        response = f"{clean_text}"

                        st.markdown(response)

                        st.session_state.messages.append({"role": "assistant", "content": response})

                except Exception as e:
                    st.session_state.messages.append({"role": "assistant", "content": f"Error: {e}"})
                    st.rerun()
