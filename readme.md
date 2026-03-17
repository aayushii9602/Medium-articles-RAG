## 1. Clone the repository
git clone https://github.com/aayushii9602/Medium-articles-RAG.git
cd Medium-articles-RAG

## 2. Create a virtual environment:
python -m venv .venv

## 3. Activate the virtual environment:
.venv\Scripts\activate

## 4. Create a .env file in the project root and add your Pinecone credentials:
PINECONE_API_KEY=<your_api_key>
PINECONE_INDEX_NAME=<your_index_name>
PINECONE_ENVIRONMENT=<your_environment>
- To obtain these values, log in to Pinecone, create a new index, and copy the corresponding API key, index name, and environment.

## 5. Install project dependencies
pip install -r requirements.txt

## 6. Download the dataset- This will download the Medium articles dataset from Kaggle.
python dataset.py

## 7. Run the application-
python app.py

## 8. the applicatoion will be up and running and then you can test endpoints

### 1.1 Hello / Root Endpoint
Method: GET
URL: /
Description: Simple health check to confirm the server is running.

### 1.2. Add a Single Document
Method: POST
URL: /documents
Description: Add a single text document to the Pinecone index. The document will be split into chunks and stored in-memory and in Pinecone.

### 1.3. Search Documents by Query
Method: POST
URL: /search
Description: Semantic search for documents in Pinecone based on a query string. Returns top 5 most similar chunks with similarity scores.

### 1.4. Upload CSV of Documents
Method: POST
URL: /upload_csv
Description: Upload a CSV file containing multiple documents. Each row is treated as a document with title, text, author, claps, reading_time, link. Chunks are added to Pinecone.

1.5. RAG (Retrieve and Generate) Query
Method: POST
URL: /rag
Description: Retrieves top 5 relevant document chunks from Pinecone based on a query and uses the Ollama model to generate an answer from context.
