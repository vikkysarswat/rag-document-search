# RAG Document Search Application

A powerful Retrieval-Augmented Generation (RAG) application that allows you to upload documents and query them using locally deployed Large Language Models (LLMs) via Ollama.

## Features

- 📁 **Multi-format Support**: Upload PDF and TXT files
- 🤖 **Local LLM Integration**: Uses Ollama for complete privacy and offline capability
- 🔍 **Semantic Search**: Vector-based document retrieval using embeddings
- 💬 **Interactive Chat Interface**: User-friendly Streamlit UI
- 📊 **Source Citations**: View the exact document chunks used to generate answers
- ⚙️ **Customizable**: Adjust model parameters, chunk sizes, and retrieval settings

## Architecture

This application uses the RAG (Retrieval-Augmented Generation) pattern:

1. **Document Processing**: Uploaded documents are split into manageable chunks
2. **Embedding Creation**: Text chunks are converted to vector embeddings
3. **Vector Storage**: Embeddings are stored in ChromaDB for efficient retrieval
4. **Query Processing**: User questions are embedded and matched with relevant document chunks
5. **Answer Generation**: Retrieved context is fed to the LLM to generate accurate answers

## Prerequisites

### Install Ollama

1. Visit [Ollama's official website](https://ollama.ai/)
2. Download and install Ollama for your operating system
3. Pull the models you want to use:

```bash
ollama pull llama2
ollama pull mistral
ollama pull nomic-embed-text  # For embeddings
```

### Verify Ollama Installation

```bash
ollama list  # Should show installed models
```

## Installation

1. **Clone the repository**:

```bash
git clone https://github.com/vikkysarswat/rag-document-search.git
cd rag-document-search
```

2. **Create a virtual environment**:

```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

3. **Install dependencies**:

```bash
pip install -r requirements.txt
```

## Usage

1. **Start the application**:

```bash
streamlit run app.py
```

2. **Access the UI**: Open your browser and navigate to `http://localhost:8501`

3. **Upload Documents**:
   - Go to the "Upload Documents" tab
   - Upload one or more PDF or TXT files
   - Click "Process Documents" to create the vector database

4. **Ask Questions**:
   - Navigate to the "Chat with Documents" tab
   - Type your question in the chat input
   - View the AI-generated answer along with source citations

## Configuration Options

### Sidebar Settings

- **Ollama Model**: Choose the LLM for answer generation (llama2, mistral, etc.)
- **Embedding Model**: Select the model for creating document embeddings
- **Temperature**: Control response randomness (0.0 = deterministic, 1.0 = creative)
- **Chunk Size**: Size of document splits (affects context window)
- **Top K Results**: Number of relevant chunks to retrieve per query

## Project Structure

```
rag-document-search/
│
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── .gitignore            # Git ignore rules
├── chroma_db/            # Vector database storage (created at runtime)
└── docs/                 # Documentation (optional)
```

## How It Works

### 1. Document Processing

```python
# Documents are loaded and split into chunks
loader = PyPDFLoader(file_path)
documents = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000)
splits = text_splitter.split_documents(documents)
```

### 2. Embedding & Storage

```python
# Create embeddings and store in vector database
embeddings = OllamaEmbeddings(model="llama2")
vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
```

### 3. Retrieval & Generation

```python
# Query the vector store and generate answers
retriever = vectorstore.as_retriever()
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
response = qa_chain({"query": user_question})
```

## Supported Models

### LLM Models
- llama2
- mistral
- codellama
- neural-chat
- llama3
- Any other model available in your Ollama installation

### Embedding Models
- llama2
- mistral
- nomic-embed-text (recommended for embeddings)

## Troubleshooting

### Ollama Connection Issues

**Problem**: "Error: Could not connect to Ollama"

**Solution**:
- Ensure Ollama is running: `ollama serve`
- Check if models are installed: `ollama list`
- Verify Ollama is accessible at `http://localhost:11434`

### Memory Issues

**Problem**: Application crashes with large documents

**Solution**:
- Reduce chunk size in the sidebar
- Process fewer documents at once
- Use a smaller embedding model

### Slow Response Times

**Problem**: Answers take too long to generate

**Solution**:
- Use a smaller, faster model (e.g., mistral instead of llama2)
- Reduce the "Top K Results" parameter
- Ensure your system meets minimum requirements for the selected model

## Performance Tips

1. **Model Selection**: Start with smaller models like `mistral` for faster responses
2. **Chunk Size**: Experiment with chunk sizes between 500-1500 for optimal results
3. **Top K**: Use 3-5 chunks for most queries to balance context and speed
4. **Hardware**: GPU acceleration significantly improves performance with Ollama

## Advanced Usage

### Custom Prompts

You can modify the prompt template in `app.py`:

```python
template = """
Use the following context to answer the question.
Context: {context}
Question: {question}
Answer:
"""
prompt = ChatPromptTemplate.from_template(template)
```

### Persistent Vector Store

The application automatically persists the vector database in `./chroma_db`, so you don't need to reprocess documents after restarting.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- [LangChain](https://github.com/langchain-ai/langchain) - Framework for LLM applications
- [Ollama](https://ollama.ai/) - Local LLM deployment
- [Streamlit](https://streamlit.io/) - UI framework
- [ChromaDB](https://www.trychroma.com/) - Vector database

## Support

For issues and questions:
- Open an issue on GitHub
- Check the [LangChain documentation](https://python.langchain.com/)
- Visit the [Ollama documentation](https://github.com/jmorganca/ollama)

## Roadmap

- [ ] Support for more document formats (DOCX, CSV, etc.)
- [ ] Multi-language support
- [ ] Advanced chat features (conversation memory, follow-up questions)
- [ ] Export chat history
- [ ] Web scraping capabilities
- [ ] Document summarization feature
- [ ] User authentication
- [ ] Cloud deployment guide

---

**Built with ❤️ using LangChain, Ollama, and Streamlit**