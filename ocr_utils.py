# ocr_utils.py
import fitz  # PyMuPDF
from PIL import Image
import io
import base64
import os
from typing import List, Tuple

# Convert PDF pages to text (fast path for text PDFs)
def extract_text_by_page(pdf_path: str) -> List[str]:
    doc = fitz.open(pdf_path)
    texts = []
    for page in doc:
        txt = page.get_text("text")
        texts.append(txt.strip() if txt else "")
    return texts

# Render PDF pages to PIL Images (one image per page)
def pdf_to_pil_images(pdf_path: str, dpi: int = 200) -> List[Image.Image]:
    doc = fitz.open(pdf_path)
    images = []
    mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    for page in doc:
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img_bytes = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        images.append(img)
    return images

# Compress/resize a PIL image and return a data URI (JPEG).
# Ensures output < max_bytes (default 3.9 MB to stay under Groq's ~4MB base64 limit).
def pil_to_data_uri(img: Image.Image, max_bytes: int = int(3.9 * 1024 * 1024)) -> str:
    buf = io.BytesIO()

    # Start with a reasonable size; iteratively lower quality and resize if necessary.
    quality = 90
    w, h = img.size
    attempt = 0
    while True:
        buf.seek(0)
        buf.truncate(0)
        # Save as JPEG to reduce size
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        size = buf.tell()
        if size <= max_bytes or attempt >= 8:
            break
        # reduce quality first, then scale down
        quality = max(20, quality - 15)
        if quality <= 30:
            # scale down dimensions by 90%
            w = int(w * 0.9)
            h = int(h * 0.9)
            img = img.resize((max(100, w), max(100, h)), Image.LANCZOS)
        attempt += 1

    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    data_uri = f"data:image/jpeg;base64,{b64}"
    return data_uri

# Simple heuristic: when page text length is large enough, treat as "text page"
def is_text_page(text: str, threshold_chars: int = 100) -> bool:
    return len(text.strip()) >= threshold_chars

# Save combined text to a file
def save_text_to_file(text: str, out_path: str):
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
