"""nano-parakeet STT REST API server."""
import io
import os
import tempfile
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

# Global model
model = None


def load_model():
    global model
    from nano_parakeet import from_pretrained
    print("Loading nano-parakeet model...")
    model = from_pretrained()
    print("Model loaded.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(title="Parakeet STT", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(503, "Model not loaded")

    # Read uploaded file
    data = await file.read()

    # Write to temp file (nano-parakeet needs a path)
    suffix = ".wav"
    if file.filename and file.filename.endswith(".ogg"):
        suffix = ".ogg"
    elif file.filename and file.filename.endswith(".m4a"):
        suffix = ".m4a"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name

    try:
        text = model.transcribe(tmp_path)
        return {"text": text}
    except Exception as e:
        raise HTTPException(500, f"Transcription failed: {e}")
    finally:
        os.unlink(tmp_path)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5000)
