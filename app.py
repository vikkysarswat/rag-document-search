import streamlit as st
from langchain_community.llms import Ollama
from langchain.prompts import ChatPromptTemplate
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain.chains import RetrievalQA
import os
import tempfile

# Page configuration
st.set_page_config(
    page_title="RAG Document Search",
    page_icon="📚",
    layout="wide"
)

# Initialize session state
if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None
if 'qa_chain' not in st.session_state:
    st.session_state.qa_chain = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Sidebar for configuration
with st.sidebar:
    st.title("⚙️ Configuration")
    
    # Model selection
    model_name = st.selectbox(
        "Select Ollama Model",
        ["llama2", "mistral", "codellama", "neural-chat", "llama3"],
        index=0
    )
    
    # Embedding model
    embedding_model = st.selectbox(
        "Select Embedding Model",
        ["llama2", "mistral", "nomic-embed-text"],
        index=0
    )
    
    # Temperature slider
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.1)
    
    # Chunk size
    chunk_size = st.number_input("Chunk Size", 500, 2000, 1000, 100)
    
    # Top K results
    top_k = st.slider("Number of relevant chunks", 1, 10, 4)
    
    st.divider()
    st.markdown("### About")
    st.info(
        "This RAG application allows you to upload documents and query them using "
        "locally deployed Ollama models. Upload your documents, and ask questions!"
    )

# Main content
st.title("📚 RAG Document Search Application")
st.markdown("### Upload documents and ask questions using local LLMs")

# Create tabs
tab1, tab2 = st.tabs(["📤 Upload Documents", "💬 Chat with Documents"])

# Tab 1: Document Upload
with tab1:
    st.header("Upload Your Documents")
    
    uploaded_files = st.file_uploader(
        "Choose PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        if st.button("Process Documents", type="primary"):
            with st.spinner("Processing documents..."):
                try:
                    all_documents = []
                    
                    # Process each uploaded file
                    for uploaded_file in uploaded_files:
                        # Save temporarily
                        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
                            tmp_file.write(uploaded_file.read())
                            tmp_path = tmp_file.name
                        
                        # Load document based on type
                        if uploaded_file.name.endswith('.pdf'):
                            loader = PyPDFLoader(tmp_path)
                        else:
                            loader = TextLoader(tmp_path)
                        
                        documents = loader.load()
                        all_documents.extend(documents)
                        
                        # Clean up temp file
                        os.unlink(tmp_path)
                    
                    # Split documents into chunks
                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=chunk_size,
                        chunk_overlap=200
                    )
                    splits = text_splitter.split_documents(all_documents)
                    
                    st.success(f"Loaded {len(all_documents)} documents and split into {len(splits)} chunks")
                    
                    # Create embeddings and vector store
                    with st.spinner("Creating embeddings..."):
                        embeddings = OllamaEmbeddings(model=embedding_model)
                        vectorstore = Chroma.from_documents(
                            documents=splits,
                            embedding=embeddings,
                            persist_directory="./chroma_db"
                        )
                        st.session_state.vectorstore = vectorstore
                    
                    # Initialize LLM
                    llm = Ollama(model=model_name, temperature=temperature)
                    
                    # Create QA chain
                    st.session_state.qa_chain = RetrievalQA.from_chain_type(
                        llm=llm,
                        chain_type="stuff",
                        retriever=vectorstore.as_retriever(search_kwargs={"k": top_k}),
                        return_source_documents=True
                    )
                    
                    st.success("✅ Documents processed successfully! Go to the Chat tab to ask questions.")
                    
                except Exception as e:
                    st.error(f"Error processing documents: {str(e)}")
    else:
        st.info("👆 Upload documents to get started")

# Tab 2: Chat Interface
with tab2:
    st.header("Chat with Your Documents")
    
    if st.session_state.qa_chain is None:
        st.warning("⚠️ Please upload and process documents first!")
    else:
        # Display chat history
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if "sources" in message:
                    with st.expander("📄 View Sources"):
                        for i, source in enumerate(message["sources"], 1):
                            st.markdown(f"**Source {i}:**")
                            st.text(source)
                            st.divider()
        
        # Chat input
        if prompt := st.chat_input("Ask a question about your documents..."):
            # Add user message to chat history
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            
            # Display user message
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        response = st.session_state.qa_chain({"query": prompt})
                        answer = response['result']
                        source_documents = response['source_documents']
                        
                        st.markdown(answer)
                        
                        # Show sources
                        if source_documents:
                            with st.expander("📄 View Sources"):
                                sources = []
                                for i, doc in enumerate(source_documents, 1):
                                    st.markdown(f"**Source {i}:**")
                                    st.text(doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content)
                                    st.divider()
                                    sources.append(doc.page_content[:500])
                        
                        # Add assistant message to chat history
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources if source_documents else []
                        })
                        
                    except Exception as e:
                        st.error(f"Error generating response: {str(e)}")
        
        # Clear chat button
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()

# Footer
st.divider()
st.markdown(
    """
    <div style='text-align: center'>
        <p>Built with ❤️ using LangChain, Ollama, and Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True
)