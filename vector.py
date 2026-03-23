# pip install sentence-transformers chromadb ollama
#
# To install Ollama, visit https://ollama.com/download and follow instructions for your OS.
# how to run: ollama run llama3

import json
import os
import chromadb
import ollama
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("keepitreal/vietnamese-sbert")

def load_data(filepath="rag.json"):
    valid_records = []
    
    if not os.path.exists(filepath):
        if os.path.exists("refined_rag_dataset.json"):
            filepath = "refined_rag_dataset.json"
        elif os.path.exists("refine_rag.json"):
            filepath = "refine_rag.json"
        else:
            return valid_records
            
    with open(filepath, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
            for item in data:
                if isinstance(item, dict) and all(k in item for k in ("id", "content", "summary", "metadata")):
                    valid_records.append(item)
        except json.JSONDecodeError:
            pass
            
    return valid_records

def prepare_text(record):
    content = record.get("content", "")
    summary = record.get("summary", "")
    return f"{content}\n{summary}"

def embed(text):
    return model.encode(text).tolist()

def store_in_chroma(records, collection_name="logistics_rag_vi", db_path="./chroma_db"):
    chroma_client = chromadb.PersistentClient(path=db_path)
    # create new collection if needed, or retrieve
    try:
        collection = chroma_client.get_collection(name=collection_name)
    except Exception:
        collection = chroma_client.create_collection(name=collection_name)
    
    ids = []
    documents = []
    metadatas = []
    embeddings = []
    
    for record in records:
        ids.append(str(record["id"]))
        text = prepare_text(record)
        documents.append(text)
        
        meta = {}
        for k, v in record.get("metadata", {}).items():
            if v is None:
                continue
            if isinstance(v, (str, int, float, bool)):
                meta[k] = v
            elif isinstance(v, list):
                meta[k] = ", ".join(str(x) for x in v)
            else:
                meta[k] = str(v)
        metadatas.append(meta)
        
    print("Encoding documents in batch... This is much faster!")
    embeddings = model.encode(documents, batch_size=32).tolist()
        
    batch_size = 100
    for i in range(0, len(ids), batch_size):
        collection.upsert(
            ids=ids[i:i+batch_size],
            documents=documents[i:i+batch_size],
            metadatas=metadatas[i:i+batch_size],
            embeddings=embeddings[i:i+batch_size]
        )

def search(query, collection_name="logistics_rag_vi", db_path="./chroma_db", top_k=5):
    chroma_client = chromadb.PersistentClient(path=db_path)
    collection = chroma_client.get_collection(name=collection_name)
    
    query_embedding = embed(query)
    query_lower = query.lower()
    where_conditions = {}
    
    if "việt nam" in query_lower:
        where_conditions["country"] = "Vietnam"
    if "toàn cầu" in query_lower:
        where_conditions["country"] = "Global"
    if "chi phí" in query_lower:
        where_conditions["impact_type"] = {"$contains": "cost"}
        
    where_clause = None
    if where_conditions:
        if len(where_conditions) == 1:
            where_clause = where_conditions
        else:
            where_clause = {"$and": [{k: v} for k, v in where_conditions.items()]}
            
    if where_clause:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_clause
        )
    else:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
    return results

def chat(prompt):
    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )
    return response["message"]["content"]

def answer(query):
    results = search(query)
    
    docs = results.get("documents", [[]])[0]
    if not docs:
        return "No relevant information found."
        
    context_str = "\n\n---\n\n".join(docs)
    prompt = f"Always answer in Vietnamese (Bắt buộc trả lời bằng Tiếng Việt).\n\nAnswer using the context below\n\nContext:\n{context_str}\n\nQuery: {query}"
    
    return chat(prompt)

if __name__ == "__main__":
    records = load_data("rag.json")
    if records:
        store_in_chroma(records)
        
    print(answer("chính sách logistics việt nam"))
