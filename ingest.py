"""Offline pipeline: load -> split -> embed -> store. Run once, or whenever data changes."""
import hashlib
import os
import shutil

from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import DATA_PATH, DB_PATH, EMBED_MODEL


def main():
    # 1. Load
    pdf_docs = DirectoryLoader(DATA_PATH, glob="*.pdf", loader_cls=PyPDFLoader).load()
    txt_docs = DirectoryLoader(DATA_PATH, glob="*.txt", loader_cls=TextLoader,
                               loader_kwargs={"encoding": "utf-8"}).load()
    docs = pdf_docs + txt_docs
    print(f"Loaded {len(docs)} pages/files")

    # 2. Split
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150, separators=["\n\n", "\n", ".", " "])
    chunks = splitter.split_documents(docs)

    # 3. Deterministic IDs: re-running ingestion can't create duplicates
    unique = {}
    for c in chunks:
        key = f"{c.metadata.get('source')}|{c.metadata.get('page')}|{c.page_content}"
        unique.setdefault(hashlib.sha256(key.encode()).hexdigest(), c)
    ids, uniq_chunks = list(unique.keys()), list(unique.values())

    # 4. Embed and store (fresh rebuild; no open handles in this process)
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)
    Chroma.from_documents(
        documents=uniq_chunks,
        embedding=HuggingFaceEmbeddings(model_name=EMBED_MODEL),
        ids=ids,
        persist_directory=DB_PATH,
    )
    print(f"Indexed {len(uniq_chunks)} chunks into '{DB_PATH}/'")


if __name__ == "__main__":
    main()
