# ocr_backend.py — Optimized for local llama3.2-vision OCR via Ollama
import os
import json
import requests
import base64
import io
import time
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image

from ocr_utils import extract_text_by_page, pdf_to_pil_images, is_text_page

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2-vision")
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "4"))
FALLBACK_TO_TESSERACT = os.getenv("FALLBACK_TO_TESSERACT", "false").lower() == "true"
VERBOSE = os.getenv("VERBOSE", "true").lower() == "true"

def _log(*args, **kwargs):
    if VERBOSE:
        print(*args, **kwargs)

# Convert PIL image to data URI (JPEG, resized safely)
def pil_to_data_uri(img: Image.Image) -> str:
    # Resize large pages (prevents Ollama timeout)
    max_dim = 1600
    img.thumbnail((max_dim, max_dim))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{b64}"

# ---------------------------
# OCR call using local Ollama llama3.2-vision
# ---------------------------
def call_local_ollama_ocr(data_uri: str, prompt: str, retries: int = 2) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            }
        ],
        "stream": False,
    }

    for attempt in range(retries):
        try:
            resp = requests.post(OLLAMA_BASE_URL, json=payload, timeout=180)
            resp.raise_for_status()
            data = resp.json()
            text = data.get("message", {}).get("content") or data.get("response", "")
            if text:
                return text.strip()
        except Exception as e:
            _log(f"OCR error (attempt {attempt+1}):", e)
            time.sleep(1.0)
    return ""

# ---------------------------
# High-level PDF OCR logic
# ---------------------------
def ocr_pdf(pdf_path: str, parallel: bool = True, per_page_prompt: str = None):
    texts = extract_text_by_page(pdf_path)
    results = [""] * len(texts)
    pages_need_image_ocr = [i for i, t in enumerate(texts) if not is_text_page(t)]

    if not pages_need_image_ocr:
        _log("No OCR required; all pages contain text.")
        return texts

    _log(f"Pages needing image OCR: {pages_need_image_ocr}")
    images = pdf_to_pil_images(pdf_path)
    tasks = {}

    base_prompt = per_page_prompt or (
        "Extract all text from this image. "
        "Preserve original formatting, indentation, and layout. "
        "If tables are present, reconstruct them as Markdown tables "
        "with headers and proper alignment."
    )

    with ThreadPoolExecutor(max_workers=MAX_WORKERS if parallel else 1) as exe:
        for idx in pages_need_image_ocr:
            img = images[idx]
            data_uri = pil_to_data_uri(img)
            tasks[exe.submit(call_local_ollama_ocr, data_uri, base_prompt)] = idx

        for fut in as_completed(tasks):
            idx = tasks[fut]
            try:
                results[idx] = fut.result()
            except Exception as e:
                _log(f"OCR failed on page {idx}:", e)
                if FALLBACK_TO_TESSERACT:
                    try:
                        import pytesseract
                        results[idx] = pytesseract.image_to_string(images[idx])
                    except Exception as e2:
                        _log("Fallback pytesseract failed:", e2)
                        results[idx] = ""
                else:
                    results[idx] = ""
            time.sleep(0.3)

    return results

def pages_to_text(pages: list, page_separator: str = "\n\n--- Page Break ---\n\n") -> str:
    return page_separator.join(pages)
