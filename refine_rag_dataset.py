import json
import logging
import re
import requests
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

import os
from dotenv import load_dotenv
load_dotenv()

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Missing GEMINI_API_KEY. Vui lòng thêm key vào tệp .env")
URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={API_KEY}"

PROMPT_TEMPLATE = """You are a senior AI data engineer specializing in building high-quality datasets for Vector RAG systems.
Your task is to transform the given JSON chunks into a production-ready RAG dataset.

### INPUT
{json_batch}

### YOUR OBJECTIVES
#### 1. REMOVE DUPLICATES
* Detect semantic duplicates (not just exact match)
* If similarity > 90%, KEEP only ONE
* Prefer the chunk that is more complete, structured, and information-dense

#### 2. REWRITE INTO ATOMIC KNOWLEDGE CHUNKS
* Convert narrative/document-style content into atomic, query-answerable knowledge
* Each chunk should contain ONE clear idea or fact
* Avoid vague introductions like "Trong quý 4/2025..." or "Chính phủ đã...".
* Instead, rewrite into direct factual statements.

#### 3. OPTIMIZE CHUNK SIZE
* Each chunk should be ~150–250 tokens.
* If too long -> split into multiple logical chunks.
* If too short -> merge with related info.

#### 4. REWRITE SUMMARY FOR RETRIEVAL
* Transform summary into dense, structured retrieval format.
* Use bullet points or compact key facts.
* Include numbers, metrics, entities.
* Remove narrative wording.

#### 5. ENRICH METADATA
Keep existing metadata AND ADD:
* "chunk_type": one of ["fact", "strategy", "regulation", "infrastructure", "global_policy"]
* "importance_score": float from 0.0 -> 1.0 (based on impact level)
* "time_range": normalized format (e.g., "2025-Q4", "2025-2035")
* "entities_normalized": list of lowercase canonical entities (no accents, English if possible)

#### 6. KEEP OUTPUT CLEAN
Return ONLY valid JSON array:
[
  {{
    "id": "...",
    "content": "...",
    "summary": "...",
    "metadata": {{ ... }}
  }}
]
NO explanations. NO extra text.
"""

def process_batch(args):
    batch, batch_idx = args
    prompt = PROMPT_TEMPLATE.format(json_batch=json.dumps(batch, ensure_ascii=False, indent=2))
    headers = {"Content-Type": "application/json"}
    data = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}}
    
    for attempt in range(4):
        try:
            logging.info(f"Calling Gemini for batch {batch_idx}... attempt {attempt+1}")
            response = requests.post(URL, headers=headers, json=data)
            if response.status_code == 200:
                res_json = response.json()
                text = res_json['candidates'][0]['content']['parts'][0]['text']
                try:
                    # Clean markdown wrappers if Gemini returns them
                    text_clean = re.sub(r'^```(?:json)?|```$', '', text.strip(), flags=re.MULTILINE).strip()
                    items = json.loads(text_clean)
                    if isinstance(items, list):
                        return items
                    else:
                        return [items]
                except Exception as e:
                    logging.error(f"JSON Parse error for batch {batch_idx}: {e}")
                    return []
            elif response.status_code == 429:
                logging.warning(f"Rate limit for batch {batch_idx}, sleeping 10s...")
                time.sleep(10)
            else:
                logging.error(f"API Error {response.status_code} for batch {batch_idx}: {response.text}")
                time.sleep(5)
        except Exception as e:
            logging.error(f"Error calling API for batch {batch_idx}: {e}")
            time.sleep(5)
            
    return []

def main():
    try:
        with open("rag_dataset.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        logging.error(f"Error loading dataset: {e}")
        return

    # Process in batches of 10
    batch_size = 10
    batches = [data[i:i + batch_size] for i in range(0, len(data), batch_size)]
    
    logging.info(f"Total chunks: {len(data)}. Total batches: {len(batches)}")
    
    refined_chunks = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        args_list = [(b, i) for i, b in enumerate(batches)]
        futures = {executor.submit(process_batch, args): args[1] for args in args_list}
        
        for future in as_completed(futures):
            idx = futures[future]
            try:
                res = future.result()
                refined_chunks.extend(res)
                logging.info(f"Batch {idx} processed, returned {len(res)} chunks. Total defined: {len(refined_chunks)}")
            except Exception as e:
                logging.error(f"Batch {idx} failed: {e}")

    # Deduplicate by ID globally, just in case
    # Actually, LLM might regenerate IDs, but they should be kept relative to original
    with open("refined_rag_dataset.json", "w", encoding="utf-8") as f:
        json.dump(refined_chunks, f, ensure_ascii=False, indent=2)

    logging.info(f"Successfully saved {len(refined_chunks)} refined chunks to refined_rag_dataset.json.")

if __name__ == "__main__":
    main()
