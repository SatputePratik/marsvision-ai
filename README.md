# MarsVision AI
NASA AI4Mars terrain semantic-segmentation platform.

**Stack:** Next.js App Router + TypeScript, FastAPI, PyTorch, segmentation-models-pytorch, Hugging Face Datasets, Docker.

Classifies image pixels into soil, bedrock, sand, and big rock. Includes DeepLabV3+ and SegFormer model paths, dataset preprocessing, training/evaluation scripts, inference API, and a Next.js dashboard.

> Dataset files and trained checkpoints are not included. Without a checkpoint, the API uses explicitly synthetic demo output. No accuracy is claimed until you train and evaluate.

## Run locally

Backend (Python 3.10/3.11):
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
Frontend:
```bash
cd frontend
npm install
cp .env.example .env.local
npm run dev
```
Frontend: http://localhost:3000 · API docs: http://localhost:8000/docs

## Docker
```bash
docker compose up --build
```

## Dataset
Hugging Face: https://huggingface.co/datasets/hassanjbara/AI4MARS
Training split: `train`; expert test splits: `test_min1`, `test_min2`, `test_min3`.
Labels: 0 soil, 1 bedrock, 2 sand, 3 big rock, 255 ignore.
Exclude rover body and range-mask pixels (beyond 30m) from loss and metrics. Resize masks with nearest-neighbour interpolation only. Keep expert test splits untouched until final evaluation.

## Train and evaluate
From `backend/`:
```bash
python -m scripts.train --model deeplabv3 --epochs 20 --batch-size 8 --image-size 320
python -m scripts.train --model segformer --epochs 20 --batch-size 8 --image-size 320
python -m scripts.evaluate --model deeplabv3 --checkpoint artifacts/deeplabv3_best.pt --split test_min3
python -m scripts.evaluate --model segformer --checkpoint artifacts/segformer_best.pt --split test_min3
```
GPU recommended. Reduce batch size/image size for limited VRAM. Evaluate per-class IoU, mean IoU, pixel accuracy, confusion matrix and support. Compare against an all-soil baseline. Big-rock support may be small and metrics variable.

## API
- `GET /api/health`
- `GET /api/models`
- `GET /api/metrics`
- `POST /api/segment` multipart form fields `file` and optional `model`
- `GET /api/demo/sample`

## Limitations
The SegFormer implementation is a compact pretrained Hugging Face integration and should be validated on the exact dataset version. This is a research/portfolio demo, not a certified rover navigation system. Dataset and pretrained-weight licenses remain with their providers.
