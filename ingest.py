import os
from pathlib import Path
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.core.config import (
    PINECONE_API_KEY, PINECONE_INDEX_NAME,
    PINECONE_REGION, EMBED_MODEL
)

embedder = SentenceTransformer(EMBED_MODEL)
pc = Pinecone(api_key=PINECONE_API_KEY)


def create_index_if_missing():
    existing = [i.name for i in pc.list_indexes()]
    if PINECONE_INDEX_NAME not in existing:
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=384,        # all-MiniLM-L6-v2 output size
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region=PINECONE_REGION)
        )
        print(f"Created index: {PINECONE_INDEX_NAME}")
    else:
        print(f"Index already exists: {PINECONE_INDEX_NAME}")


def load_file(path: str):
    if path.endswith(".pdf"):
        return PyPDFLoader(path).load()
    elif path.endswith(".docx"):
        return Docx2txtLoader(path).load()
    return []


def ingest_docs(docs_folder: str = "docs/"):
    create_index_if_missing()
    index = pc.Index(PINECONE_INDEX_NAME)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    all_vectors = []
    files = list(Path(docs_folder).glob("**/*.pdf")) + \
            list(Path(docs_folder).glob("**/*.docx"))

    if not files:
        print("No documents found in docs/ folder.")
        return

    for file in files:
        print(f"Processing: {file.name}")
        docs = load_file(str(file))
        chunks = splitter.split_documents(docs)

        for i, chunk in enumerate(chunks):
            text = chunk.page_content.strip()
            if not text:
                continue

            vector = embedder.encode(text).tolist()
            vector_id = f"{file.stem}-{i}"

            all_vectors.append({
                "id": vector_id,
                "values": vector,
                "metadata": {
                    "text": text,
                    "source": file.name
                }
            })

    # Upsert in batches of 100
    batch_size = 100
    for i in range(0, len(all_vectors), batch_size):
        batch = all_vectors[i:i + batch_size]
        index.upsert(vectors=batch)
        print(f"Uploaded {min(i + batch_size, len(all_vectors))}/{len(all_vectors)} chunks")

    print(f"\nDone. {len(all_vectors)} chunks indexed into Pinecone.")


if __name__ == "__main__":
    ingest_docs()