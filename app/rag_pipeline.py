import uuid
import cohere
from pinecone import Pinecone, ServerlessSpec
from langchain.text_splitter import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import os

load_dotenv()  # Loads variables from .env

COHERE_API_KEY = os.getenv("COHERE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv("INDEX_NAME")
REGION = os.getenv("REGION")

cohere_client = cohere.Client(COHERE_API_KEY)
pinecone_client = Pinecone(api_key=PINECONE_API_KEY)

# Initialize Pinecone index
if INDEX_NAME not in pinecone_client.list_indexes().names():
    pinecone_client.create_index(
        name=INDEX_NAME,
        dimension=1024,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region=REGION)
    )

vector_index = pinecone_client.Index(INDEX_NAME)

def process_and_index_document(text: str) -> int:
    """
    Process and index text by chunking it and storing embeddings in Pinecone vector database.
    
    This function takes raw text input, splits it into manageable chunks using a recursive
    character text splitter, generates embeddings for each chunk using Cohere's multilingual
    embedding model, and stores the chunks with their embeddings in a Pinecone index for
    later retrieval and similarity search.
    
    Parameters:
        text (str): The raw text content to be processed and indexed. Can be any length
                   as it will be automatically chunked into smaller pieces.
    
    Returns:
        int: The total number of text chunks created and stored in the Pinecone index.
             This represents how many pieces the original text was split into.
    
    Raises:
        Exception: May raise exceptions if there are issues with:
                  - Cohere API calls for embedding generation
                  - Pinecone API calls for vector storage
                  - Text splitting operations
    """
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    text_chunks = text_splitter.split_text(text)

    chunk_embeddings = cohere_client.embed(
        texts=text_chunks, 
        model="embed-multilingual-v3.0", 
        input_type="search_document"
    ).embeddings

    vector_records = []
    for i, (text_chunk, embedding) in enumerate(zip(text_chunks, chunk_embeddings)):
        vector_records.append({
            "id": str(uuid.uuid4()),
            "values": embedding,
            "metadata": {"text": text_chunk, "chunk_id": i}
        })
    vector_index.upsert(vectors=vector_records)
    return len(text_chunks)

def generate_answer_with_context(query: str, top_k: int = 3) -> dict:
    """
    Perform Retrieval-Augmented Generation (RAG) query to answer questions using indexed context.
    
    This function implements a complete RAG pipeline that retrieves relevant context from
    the Pinecone vector database based on semantic similarity to the input query, then
    uses Cohere's language model to generate a contextual answer based on the retrieved
    information. If no relevant context is found, the model will indicate it doesn't know.
    
    Parameters:
        query (str): The question or query string to be answered. This will be embedded
                    and used to search for similar content in the vector database.
        top_k (int, optional): The number of most similar text chunks to retrieve from
                              the vector database for context. Defaults to 3. Higher values
                              provide more context but may include less relevant information.
    
    Returns:
        dict: A dictionary containing two keys:
              - "answer" (str): The generated answer from the language model based on
                               the retrieved context
              - "contexts" (list): A list of the text chunks that were used as context
                                  for generating the answer
    
    Raises:
        Exception: May raise exceptions if there are issues with:
                  - Cohere API calls for embedding or text generation
                  - Pinecone API calls for vector similarity search
                  - JSON parsing of the response format
    """
    query_embedding = cohere_client.embed(
        texts=[query], 
        model="embed-multilingual-v3.0", 
        input_type="search_document"
    ).embeddings[0]

    search_results = vector_index.query(vector=query_embedding, top_k=top_k, include_metadata=True)
    retrieved_contexts = [match["metadata"]["text"] for match in search_results["matches"]]

    prompt = f"""
    Use the context below to answer the question.
    If not found, say: "Tôi không biết".

    Context: {retrieved_contexts}
    Question: {query}
    Answer:
    """
    generated_response = cohere_client.generate(
        model="command-r-plus", 
        prompt=prompt, 
        max_tokens=200, 
        temperature=0.3
    )
    return {"answer": generated_response.generations[0].text.strip(), "contexts": retrieved_contexts}