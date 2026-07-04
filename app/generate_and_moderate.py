import os
import uuid
import logging
from typing import List, Tuple
from PIL import Image
import numpy as np
import torch

from diffusers import StableDiffusionPipeline
from nudenet import NudeClassifier
import insightface

# Config from env
MODEL_ID = os.getenv("MODEL_ID", "runwayml/stable-diffusion-v1-5")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "/app/outputs")
ALLOW_ADULT_NSFW = os.getenv("ALLOW_ADULT_NSFW", "true").lower() == "true"
MIN_AGE_THRESHOLD = int(os.getenv("MIN_AGE_THRESHOLD", "18"))

os.makedirs(OUTPUT_DIR, exist_ok=True)
LOG_FILE = "/app/logs/generation.log"
logging.basicConfig(filename=LOG_FILE, level=logging.INFO, format="%(asctime)s %(message)s")

# Parameter clamps (server-side)
GUIDANCE_MIN, GUIDANCE_MAX = 3.0, 12.0
STEPS_MIN, STEPS_MAX = 10, 80
NUM_IMAGES_MIN, NUM_IMAGES_MAX = 1, 4

class ModelService:
    def __init__(self):
        logging.info("Loading models...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # Load diffusion model
        self.pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16 if device=="cuda" else torch.float32)
        if device == "cuda":
            self.pipe = self.pipe.to(device)
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                logging.warning("xformers not available")
        # Local NSFW classifier
        self.nsfw = NudeClassifier()
        # Face/age best-effort model
        self.face_model = insightface.app.FaceAnalysis()
        try:
            self.face_model.prepare(ctx_id=0, det_size=(640,640))
        except Exception:
            # fallback: CPU
            self.face_model.prepare(ctx_id=-1, det_size=(640,640))
        logging.info("Models loaded")

    def estimate_age(self, pil_img: Image.Image):
        img = np.array(pil_img.convert("RGB"))
        try:
            faces = self.face_model.get(img)
            if not faces:
                return None
            # insightface face object may have age attribute in certain models
            age = getattr(faces[0], "age", None)
            if age is not None:
                return int(age)
        except Exception as e:
            logging.warning(f"Age estimation failed: {e}")
        return None

    def run_nsfw_check(self, path: str):
        try:
            res = self.nsfw.classify(path)
            return res.get(path, res)
        except Exception as e:
            logging.error(f"NSFW classifier failed: {e}")
            return {}

    def generate_and_filter(self, prompt: str, seed: int | None = None, guidance_scale: float | None = None, steps: int | None = None, num_images: int | None = 1) -> List[Tuple[str, dict, int | None]]:
        # Apply clamps and defaults
        guidance = min(max(GUIDANCE_MIN, guidance_scale if guidance_scale else 7.5), GUIDANCE_MAX)
        steps_v = min(max(STEPS_MIN, steps if steps else 28), STEPS_MAX)
        num = min(max(NUM_IMAGES_MIN, num_images if num_images else 1), NUM_IMAGES_MAX)

        generator = torch.Generator(device="cuda") if torch.cuda.is_available() else torch.Generator()
        if seed is not None:
            try:
                generator = generator.manual_seed(int(seed))
            except Exception:
                pass

        out = self.pipe(prompt, guidance_scale=guidance, num_inference_steps=steps_v, generator=generator, num_images_per_prompt=num)
        saved = []
        for img in out.images:
            fname = os.path.join(OUTPUT_DIR, f"{uuid.uuid4().hex}.png")
            img.save(fname)
            logging.info(f"Temp saved {fname} prompt='{prompt[:120]}'")
            nsfw_out = self.run_nsfw_check(fname)
            logging.info(f"NSFW output for {fname}: {nsfw_out}")
            age = self.estimate_age(img)
            logging.info(f"Age estimate for {fname}: {age}")

            # Decide per policy
            porn_score = nsfw_out.get("porn", nsfw_out.get("nudity", 0)) if isinstance(nsfw_out, dict) else 0.0
            if not ALLOW_ADULT_NSFW and porn_score > 0.5:
                logging.info(f"Rejected {fname}: adult NSFW not allowed by config")
                try:
                    os.remove(fname)
                except Exception:
                    pass
                continue
            if age is not None and age < MIN_AGE_THRESHOLD:
                logging.warning(f"Rejected {fname}: estimated age {age} < {MIN_AGE_THRESHOLD}")
                try:
                    os.remove(fname)
                except Exception:
                    pass
                continue

            # Accept
            saved.append((fname, nsfw_out, age))
            logging.info(f"Accepted {fname}")
        return saved
