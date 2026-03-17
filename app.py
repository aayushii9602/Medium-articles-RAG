from flask import Flask, request, jsonify
from pydantic import BaseModel, ValidationError
from typing import Optional
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv
from transformers import pipeline
import pandas as pd
import os
import uuid
import ollama

# -------------------------------
# Load environment variables
# -------------------------------
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT")  # e.g., us-west1-gcp

# -------------------------------
# Initialize Pinecone client
# -------------------------------
pc = Pinecone(api_key=PINECONE_API_KEY)

# Check and create index if it doesn't exist
if PINECONE_INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=PINECONE_INDEX_NAME,
        dimension=384,  # all-MiniLM-L6-v2 embedding dimension
        metric='cosine',  # similarity metric
        spec=ServerlessSpec(cloud='aws', region='us-west-2')  # adjust region if needed
    )

# Connect to the index
index = pc.Index(PINECONE_INDEX_NAME)

# -------------------------------
# Initialize Flask & Embedding Model
# -------------------------------
app = Flask(__name__)
model = SentenceTransformer('all-MiniLM-L6-v2')

# In-memory storage for document metadata
documents = {}

# -------------------------------
# Pydantic Models
# -------------------------------
class Document(BaseModel):
    id: str
    title: str
    content: str
    metadata: Optional[dict] = None

class Query(BaseModel):
    query: str

def chunk_text(text, chunk_size=300, overlap=50):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size - overlap):
        chunk = words[i:i + chunk_size]
        chunks.append(" ".join(chunk))

    return chunks

# -------------------------------
# Routes
# -------------------------------
@app.route('/')
def hello():
    return 'Hello, Semantic Search with Pinecone SDK v5+!'

@app.route('/documents', methods=['POST'])
def add_document():
    try:
        doc_data = request.json
        doc = Document(**doc_data)
    except ValidationError as e:
        return jsonify({"error": e.errors()}), 400

    chunks = chunk_text(doc.content)

    for i, chunk in enumerate(chunks):

        embedding = model.encode(chunk, normalize_embeddings=True).tolist()

        # Store in Pinecone
        chunk_id = f"{doc.id}_{i}"
        documents[chunk_id] = {
            "title": doc.title,
            "content": chunk,
            "metadata": doc.metadata
        }

        index.upsert(vectors=[(chunk_id, embedding)])

    return jsonify({"message": "Document added", "id": doc.id})

@app.route('/search', methods=['POST'])
def search_docs():
    try:
        query_data = request.json
        q = Query(**query_data)
    except ValidationError as e:
        return jsonify({"error": e.errors()}), 400

    # Generate query embedding
    query_embedding = model.encode(q.query, normalize_embeddings=True).tolist()

    # Query Pinecone top 5
    search_response = index.query(vector=query_embedding, top_k=5, include_values=False)

    results = []
    for match in search_response.matches:
        doc_id = match.id
        score = match.score
        doc = documents.get(doc_id, {})
        results.append({
            "id": doc_id,
            "title": doc.get("title", ""),
            "similarity_score": score
        })

    return jsonify({"results": results})


@app.route('/upload_csv', methods=['POST'])
def upload_csv():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    try:
        df = pd.read_csv(file)

        for _, row in df.iterrows():
            doc_id = str(uuid.uuid4())  # generate unique ID per document
            title = str(row.get('title', 'Untitled'))
            content = str(row.get('text', ''))
            metadata = {
                "author": row.get('author', ''),
                "claps": row.get('claps', ''),
                "reading_time": row.get('reading_time', ''),
                "link": row.get('link', '')
            }

            chunks = chunk_text(content)

            for i, chunk in enumerate(chunks):
                chunk_id = f"{doc_id}_{i}"

                embedding = model.encode(chunk, normalize_embeddings=True).tolist()

                index.upsert(vectors=[(chunk_id, embedding)])

                documents[chunk_id] = {
                    "title": title,
                    "content": chunk,
                    "metadata": metadata
                }

        return jsonify({"message": f"{len(df)} documents uploaded successfully."})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/rag', methods=['POST'])
def rag_query():
    try:
        query_data = request.json
        q = Query(**query_data)
    except ValidationError as e:
        return jsonify({"error": e.errors()}), 400

    # Embed query
    query_embedding = model.encode(q.query, normalize_embeddings=True).tolist()

    # Retrieve top 5 chunks
    search_response = index.query(vector=query_embedding, top_k=5, include_values=False)

    contexts = [documents.get(match.id, {}).get("content", "") for match in search_response.matches]

    context_text = "\n\n".join(contexts)[:5000]

    prompt = f"""
    Answer the question based only on the context.

    Context:
    {context_text}

    Question:
    {q.query}

    Answer:
    """

    # Generate answer using Ollama
    import ollama
    response = ollama.chat(
        model='mistral',
        messages=[{"role": "user", "content": prompt}]
    )

    answer = response['message']['content']

    return jsonify({
        "query": q.query,
        "answer": answer,
        "context_used": contexts
    })
# -------------------------------
# Run app
# -------------------------------
if __name__ == '__main__':
    app.run(debug=True)