FROM pytorch/pytorch:2.2.0-cuda11.8-cudnn8-runtime

# Basic deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git curl build-essential && \
    rm -rf /var/lib/apt/lists/*

# Create app dir
WORKDIR /app

# Copy files
COPY ./app /app/app
COPY requirements.txt /app/requirements.txt
COPY .env.example /app/.env.example

# Install Python requirements
RUN pip --no-cache-dir install -r requirements.txt

# Expose port
ENV PORT=8080
EXPOSE 8080

# Entrypoint: run uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
