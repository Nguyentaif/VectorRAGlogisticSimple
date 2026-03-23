import chromadb
import ollama
from sentence_transformers import SentenceTransformer

# Load embedding model (phù hợp với vector.py)
model = SentenceTransformer("keepitreal/vietnamese-sbert")

def embed(text):
    return model.encode(text).tolist()

# Load DB
def load_collection(db_path="./chroma_db", collection_name="logistics_rag_vi"):
    client = chromadb.PersistentClient(path=db_path)
    return client.get_collection(name=collection_name)

# Search function (reuse logic)
def search(query, collection, top_k=5):
    query_embedding = embed(query)
    query_lower = query.lower()

    filters = []

    if "việt nam" in query_lower:
        filters.append({"country": "Vietnam"})

    if "toàn cầu" in query_lower:
        filters.append({"country": "Global"})

    
    # build where clause đúng chuẩn
    if len(filters) == 1:
        where_clause = filters[0]
    elif len(filters) > 1:
        where_clause = {"$and": filters}
    else:
        where_clause = None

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
# LLM
def chat(prompt):
    response = ollama.chat(
        model="llama3",   # đổi nếu bạn dùng llama3
        messages=[{"role": "user", "content": prompt}]
    )
    return response["message"]["content"]

# Answer
def answer(query, collection):
    results = search(query, collection)
    docs = results.get("documents", [[]])[0]

    if not docs:
        return "No relevant information found."

    docs = docs[:3]  # lấy top 3
    context_str = "\n\n---\n\n".join(docs)

    prompt = f"""
You are a logistics policy expert.

ONLY use the provided context.
DO NOT add outside knowledge.
**You MUST ALWAYS answer in Vietnamese (Tiếng Việt). DO NOT answer in English.**

Context:
{context_str}

Question: {query}

Answer in bullet points (in Vietnamese).
"""

    return chat(prompt)

# Chat loop
if __name__ == "__main__":
    print("Loading RAG system...")
    collection = load_collection()

    print("Ready! Type 'exit' to quit.\n")

    while True:
        query = input(">>> ")

        if query.lower() in ["exit", "quit"]:
            break

        response = answer(query, collection)
        print("\n" + response + "\n")