# Logistics Policy RAG System

Dự án này là một hệ thống RAG (Retrieval-Augmented Generation) được thiết kế để trích xuất, xử lý và truy vấn thông tin từ các tài liệu chính sách logistics (PDF). Hệ thống sử dụng Google Gemini để xử lý dữ liệu và Ollama (Llama 3) để trả lời câu hỏi dựa trên ngữ cảnh đã được tìm kiếm.

## Quy trình hoạt động (Pipeline)

Quy trình xử lý dữ liệu bao gồm 5 bước chính:
1.  **Extract**: Trích xuất văn bản thô từ tệp PDF.
2.  **Build**: Sử dụng LLM để dọn dẹp, phân đoạn (chunking) và làm giàu metadata.
3.  **Refine**: Tối ưu hóa các đoạn văn bản (atomic chunks) và loại bỏ trùng lặp.
4.  **Vectorize**: Nhúng (embedding) dữ liệu và lưu trữ vào cơ sở dữ liệu Vector (ChromaDB).
5.  **Chat**: Giao diện hỏi đáp dựa trên dữ liệu đã xử lý.

---

## Yêu cầu hệ thống

*   Python 3.10+
*   [Ollama](https://ollama.com/) (đã cài đặt model `llama3`)
*   Google Gemini API Key (được sử dụng trong các script xử lý dữ liệu)

---

## Cài đặt

### 1. Cài đặt các thư viện Python
Chạy lệnh sau để tạo môi trường và cài đặt các phụ thuộc cần thiết:
```bash
python -m venv venv
.\venv\Scripts\activate
pip install pymupdf requests sentence-transformers chromadb ollama python-dotenv
```

### 2. Thiết lập Biến môi trường (.env)
1. Đổi tên tệp `.env.example` thành `.env` (hoặc tạo một tệp `.env` mới).
2. Dán API key Gemini của bạn vào tệp `.env` vừa tạo:
```
GEMINI_API_KEY=your_gemini_api_key_here
```


### 2. Thiết lập Ollama
Đảm bảo Ollama đang chạy và tải model `llama3`:
```bash
ollama run llama3
```

---

## Hướng dẫn sử dụng

Thực hiện theo thứ tự các bước dưới đây:

### Bước 1: Trích xuất văn bản từ PDF
Đảm bảo tệp PDF mục tiêu đã có sẵn trong thư mục. Chạy:
```bash
python extract.py
```
*Kết quả: Tạo ra tệp `raw_text.txt`.*

### Bước 2: Xây dựng bộ dữ liệu (Concurrent)
Script này sẽ gọi Gemini API để phân tích văn bản thô. Vì gọi nhiều API nên hãy sử dụng phiên bản chạy đa luồng (concurrent) để tăng tốc:
```bash
python build_rag_dataset_concurrent.py
```
*(Lưu ý: Bạn có thể dùng `build_rag_dataset.py` cũ nếu muốn chạy tuần tự, nhưng bản concurrent nhanh và đáng tin cậy hơn vì đã được tích hợp regex làm sạch dữ liệu).*
*Kết quả: Tạo ra tệp `rag_dataset.json`.*

### Bước 3: Tinh chỉnh dữ liệu
Tối ưu hóa dữ liệu để đạt chất lượng tốt nhất cho việc truy vấn:
```bash
python refine_rag_dataset.py
```
*Kết quả: Tạo ra tệp `refined_rag_dataset.json`.*

### Bước 4: Vector hóa và Lưu trữ
Nhúng dữ liệu vào ChromaDB:
```bash
python vector.py
```
*Dữ liệu sẽ được lưu tại thư mục `chroma_db/`.*

### Bước 5: Chat với hệ thống
Bắt đầu đặt câu hỏi về chính sách logistics:
```bash
python chat.py
```

---

## Cấu trúc thư mục chính

- `extract.py`: Trích xuất text từ PDF sử dụng PyMuPDF.
- `build_rag_dataset_concurrent.py`: Chunking và metadata enrichment qua Gemini (chạy đa luồng, nhanh và ổn định hơn bản thường).
- `build_rag_dataset.py`: Bản sao lưu (chạy tuần tự).
- `refine_rag_dataset.py`: Làm sạch và tối ưu hóa chunk qua Gemini.
- `vector.py`: Xử lý embedding (Tiếng Việt `keepitreal/vietnamese-sbert` hoặc tương đương) và lưu trữ ChromaDB.
- `chat.py`: Giao diện dòng lệnh hỏi đáp RAG.
- `chroma_db/`: Thư mục lưu trữ cơ sở dữ liệu vector.

---
