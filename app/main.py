import os
import uuid
import logging
from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel
from dotenv import load_dotenv
from .generate_and_moderate import ModelService

load_dotenv()
AUTH_TOKEN = os.getenv("AUTH_TOKEN")
if not AUTH_TOKEN:
    raise RuntimeError("AUTH_TOKEN must be set in environment")

LOG_DIR = "/app/logs"
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(filename=os.path.join(LOG_DIR, "service.log"), level=logging.INFO, format="%(asctime)s %(message)s")

app = FastAPI(title="Internal Image Generator")

class GenerateRequest(BaseModel):
    prompt: str
    seed: int | None = None
    guidance_scale: float | None = None
    steps: int | None = None
    num_images: int | None = 1

# Lazy init of heavy models
_service: ModelService | None = None

def get_service():
    global _service
    if _service is None:
        _service = ModelService()
    return _service

def check_auth(authorization: str | None):
    if not authorization:
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid Authorization schema")
    token = authorization.split(" ", 1)[1].strip()
    if token != AUTH_TOKEN:
        raise HTTPException(status_code=403, detail="Invalid token")
    return True

@app.post("/generate")
async def generate(req: GenerateRequest, authorization: str | None = Header(None)):
    check_auth(authorization)
    service = get_service()
    job_id = uuid.uuid4().hex
    logging.info(f"Job {job_id} submitted prompt={req.prompt[:120]}")
    # Run synchronously for this minimal example (consider background tasks for heavy load)
    results = service.generate_and_filter(
        prompt=req.prompt,
        seed=req.seed,
        guidance_scale=req.guidance_scale,
        steps=req.steps,
        num_images=req.num_images
    )
    logging.info(f"Job {job_id} done, saved={len(results)}")
    return {"job_id": job_id, "saved": [{"file": r[0], "nsfw": r[1], "age_estimate": r[2]} for r in results]}

@app.get("/health")
def health():
    return {"status": "ok"}
