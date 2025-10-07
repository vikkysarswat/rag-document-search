from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="rag-document-search",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="RAG-based document search application using LangChain and Ollama",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/vikkysarswat/rag-document-search",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Topic :: Software Development :: Libraries :: Application Frameworks",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "streamlit>=1.29.0",
        "langchain>=0.1.0",
        "langchain-community>=0.0.10",
        "chromadb>=0.4.22",
        "pypdf>=3.17.4",
        "tiktoken>=0.5.2",
        "ollama>=0.1.6",
        "sentence-transformers>=2.2.2",
    ],
)