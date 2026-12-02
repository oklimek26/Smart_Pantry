FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/home/pantry/.cache/huggingface YOLO_CONFIG_DIR=/home/pantry/.config/Ultralytics
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 pantry
WORKDIR /home/pantry/app
COPY --chown=pantry:pantry requirements.txt *.py ./
COPY --chown=pantry:pantry backend/ backend/
COPY --chown=pantry:pantry frontend/ frontend/
COPY --chown=pantry:pantry assets/ assets/
COPY --chown=pantry:pantry results/ results/
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install -r requirements.txt
USER pantry
EXPOSE 7860
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1", "--no-access-log"]
