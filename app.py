# app.py
import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import tempfile
from typing import Dict
from dotenv import load_dotenv

from ocr_backend import ocr_pdf, pages_to_text

load_dotenv()
app = FastAPI(title="PDF OCR via Groq")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ocr")
async def ocr_endpoint(file: UploadFile = File(...)):
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF uploads are supported.")
    # write to temp file
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_name = tmp.name
        content = await file.read()
        tmp.write(content)

    try:
        pages = ocr_pdf(tmp_name)
        text = pages_to_text(pages)
        return JSONResponse({"ok": True, "pages": pages, "text": text})
    finally:
        try:
            os.remove(tmp_name)
        except Exception:
            pass

# Run: uvicorn app:app --reload --port 8000
