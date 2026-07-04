# Internal Image Generation + Moderation Service

This repo provides a minimal self-hosted image generation service (Stable Diffusion) with an integrated local moderation pipeline that allows consenting-adult NSFW while enforcing checks to block illegal content (e.g., probable minors). It is intended for internal/private use only.

WARNING: You must not use this to generate illegal content. This service includes heuristics but they are imperfect — implement human review for flagged/ambiguous outputs.

Features
- FastAPI server with an authenticated /generate endpoint.
- Stable Diffusion (diffusers) inference (model specified by MODEL_ID).
- NudeNet NSFW classifier + best-effort face age heuristic (insightface).
- Parameter clamping and server-side validation.
- Logs prompts, parameters, classifier outputs, and decisions.

Prerequisites
- GPU with CUDA (recommended 8GB+ for SD v1.5; 24GB+ for SDXL).
- Docker + NVIDIA Container Toolkit (or run locally with a Python env).
- Hugging Face token with access to the checkpoint (if using gated models).

Environment variables (see .env.example)
- HUGGINGFACE_TOKEN: (optional) HF token to download model.
- MODEL_ID: diffusers model id or path (default: runwayml/stable-diffusion-v1-5).
- AUTH_TOKEN: Bearer token for API auth.
- ALLOW_ADULT_NSFW: "true" to allow adult nudity; still enforces under‑age blocking.
- MIN_AGE_THRESHOLD: integer, e.g., 18.
- OUTPUT_DIR: where generated images are stored.

Quick start (docker-compose)
1. Place your model or provide HF token (see notes below).
2. Copy .env.example -> .env and set AUTH_TOKEN and any other vars.
3. Build & run:
   docker compose up --build

4. Example request:
   curl -H "Authorization: Bearer $AUTH_TOKEN" -X POST "http://localhost:8080/generate" \
     -H "Content-Type: application/json" \
     -d '{"prompt":"photorealistic, consenting adults, intimate portrait", "seed":42}'

Model setup notes
- You can set MODEL_ID to an HF checkpoint (requires HUGGINGFACE_TOKEN) or mount local model weights into /models.
- For best performance, use fp16 and xformers where available. See variable `USE_XFORMERS` in docker-compose (and inside code).

Security & operational notes (must read)
- This service is intended for internal use only. Do NOT expose it publicly.
- Use strong AUTH_TOKEN and network isolation (VPN, private VPC).
- Keep logs and generated assets encrypted; limit retention.
- Age estimation is best-effort — rely on human review for edge cases.
- If you plan to fine-tune models, ensure dataset consent and legality.

If you want, I can:
- Add a basic web UI for human review and queueing.
- Expand the video pipeline (frame generation + interpolation + encode).
- Draft a minimal privacy/compliance policy and retention policy for your internal system.
