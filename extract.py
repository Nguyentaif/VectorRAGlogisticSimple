import pymupdf
import sys

doc = pymupdf.open("2025 11bc quy dinh chinh sach quy 42025.pdf")
text = ""
for page in doc:
    text += page.get_text()

print(f"Total characters: {len(text)}")
with open("raw_text.txt", "w", encoding="utf-8") as f:
    f.write(text)
