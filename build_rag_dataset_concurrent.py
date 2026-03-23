import json
import logging
import os
import re
import requests
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

from dotenv import load_dotenv
load_dotenv()

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Missing GEMINI_API_KEY. Vui lòng thêm key vào tệp .env")
URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={API_KEY}"

PROMPT_TEMPLATE = """You are an expert AI data engineer and logistics policy analyst.

Your task is to transform a raw PDF document into a high-quality, production-ready Vector RAG dataset.

You must perform ALL steps below in a single pipeline:
- Clean text
- Segment into semantic chunks
- Enrich metadata
- Optimize for retrieval

========================
INPUT
========================
{chunk_text}
========================
STEP 1 — CLEAN TEXT
========================

- Remove noise: page numbers, repeated headers/footers, OCR artifacts, duplicated phrases
- Normalize: fix spacing, merge broken sentences, ensure text is readable Vietnamese
- DO NOT lose information

========================
STEP 2 — SEMANTIC CHUNKING
========================

Split text into chunks with STRICT rules:
- Each chunk must: contain ONE coherent idea, be 120–300 tokens, contain full sentences only
- DO NOT: cut mid-sentence, merge unrelated topics, create overly long chunks
For each chunk, also extract:
- section (e.g. "1", "2.3")
- subsection (short descriptive title)

========================
STEP 3 — METADATA ENRICHMENT
========================

For EACH chunk, generate:
1. summary: 1–2 sentences, capture key policy + impact
2. title: max 12 words, reflect core idea
3. country: Choose ONE: ["Vietnam", "EU", "US", "UK", "India", "Egypt", "Bangladesh", "Global"]
4. policy_type: Choose ONE: ["law", "decree", "circular", "strategy", "report"]
5. transport_type: Choose ONE: ["air", "sea", "land", "multimodal", "none"]
6. impact_type (ARRAY): Choose 1–3: ["cost", "compliance", "infrastructure", "digital", "trade", "environment"]
7. entities: Extract policy names (e.g. "Nghị quyết 389/NQ-CP"), organizations, agreements, systems. VERY IMPORTANT.
8. keywords: Extracted keywords based on content.
9. doc_id: "REPORT-Q4-2025"
10. source: "2025 11bc quy dinh chinh sach quy 42025.pdf"
11. date: "2025-Q4"

========================
OUTPUT FORMAT
========================

Return ONLY a JSON array, nothing else:
[
  {{
    "id": "{prefix}_0001",
    "content": "...clean Vietnamese text...",
    "summary": "...",
    "metadata": {{
      "doc_id": "REPORT-Q4-2025",
      "title": "...",
      "section": "...",
      "subsection": "...",
      "country": "...",
      "policy_type": "...",
      "transport_type": "...",
      "impact_type": ["...", "..."],
      "entities": ["...", "..."],
      "keywords": ["...", "..."],
      "source": "2025 11bc quy dinh chinh sach quy 42025.pdf",
      "date": "2025-Q4"
    }}
  }}
]
"""

def call_gemini(args):
    chunk_text, chunk_idx = args
    prompt = PROMPT_TEMPLATE.format(chunk_text=chunk_text, prefix=f"chunk_{chunk_idx}")
    headers = {"Content-Type": "application/json"}
    data = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}}
    
    for attempt in range(4):
        try:
            logging.info(f"Calling Gemini for segment {chunk_idx}... attempt {attempt+1}")
            response = requests.post(URL, headers=headers, json=data)
            if response.status_code == 200:
                res_json = response.json()
                text = res_json['candidates'][0]['content']['parts'][0]['text']
                
                try:
                    # Clean markdown wrappers if Gemini returns them
                    text_clean = re.sub(r'^```(?:json)?|```$', '', text.strip(), flags=re.MULTILINE).strip()
                    items = json.loads(text_clean)
                    if isinstance(items, list):
                        for j, item in enumerate(items):
                            item['id'] = f"chunk_{chunk_idx:04d}_{j:02d}"
                        return items
                    else:
                        items['id'] = f"chunk_{chunk_idx:04d}_00"
                        return [items]
                except Exception as e:
                    logging.error(f"JSON Parse error for segment {chunk_idx}: {e}")
                    return []
            elif response.status_code == 429:
                logging.warning(f"Rate limit for segment {chunk_idx}, sleeping 10s...")
                time.sleep(10)
            else:
                logging.error(f"API Error {response.status_code} for seg {chunk_idx}: {response.text}")
                time.sleep(5)
        except Exception as e:
            logging.error(f"Error calling API for seg {chunk_idx}: {e}")
            time.sleep(5)
            
    return []

def main():
    with open("raw_text.txt", "r", encoding="utf-8") as f:
        text = f.read()
    
    chunk_size = 6000
    overlap = 500
    segments = []
    
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            prev_newline = text.rfind(r'\n', start, end)
            if prev_newline != -1 and (end - prev_newline) < 1500:
                end = prev_newline
        segments.append(text[start:end])
        start = end - overlap
        if end >= len(text):
            break

    logging.info(f"Total segments to process: {len(segments)}")
    
    all_chunks = []
    # Gemini free tier allows 15 requests per minute (RPM).
    # so we should use a small thread pool to avoid hitting limits constantly
    with ThreadPoolExecutor(max_workers=3) as executor:
        args_list = [(seg, i) for i, seg in enumerate(segments)]
        futures = {executor.submit(call_gemini, args): args[1] for args in args_list}
        
        for future in as_completed(futures):
            idx = futures[future]
            try:
                res = future.result()
                all_chunks.extend(res)
                logging.info(f"Segment {idx} processed, returned {len(res)} chunks. Total: {len(all_chunks)}")
            except Exception as e:
                logging.error(f"Segment {idx} failed: {e}")

    with open("rag_dataset.json", "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    logging.info("Successfully saved dataset.")

if __name__ == "__main__":
    main()
