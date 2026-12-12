# PDC Assignment 2 – Food-101 classifier with Kaggle multi-GPU training, Docker serving and Jenkins retraining

**Student:** FA23-BCS-044 · **Course:** CSC334 Parallel and Distributed Computing (Fall 2026)

## Layout

| Path | What it is |
|---|---|
| `config/FA23-BCS-044.json` | personal config from the instructor (seed, fractions, repo names) |
| `split.py` | instructor's split script (unchanged) → `train.txt` (70,700) / `test.txt` (20,200) |
| `data/` | data batches (`batch_XX.csv`, columns `image_id,label`) – a push here triggers Jenkins |
| `kaggle/train.py` | Kaggle script kernel: ResNet-50 fine-tuning on GPU T4 x2 (first run or retrain) |
| `kaggle/kernel-metadata.json` | Kaggle kernel settings (GPU, internet, dataset sources) |
| `app/main.py` | FastAPI app: `GET /accuracy`, `POST /predict` |
| `Dockerfile` | CPU image that serves `app/` (with `model.pt` + `metrics.json` from Kaggle) |
| `jenkins/build.sh` | the Jenkins Execute-shell step (batch → Kaggle retrain → gate → Docker deploy) |
| `scripts/` | one-time helpers (VM setup, Kaggle datasets, first training/deploy, test batch) |

## Pipeline

1. A commit adds `data/batch_XX.csv` → GitHub webhook → Jenkins Freestyle job.
2. Jenkins uploads the batch as a new version of the private Kaggle dataset `fa23-bcs-044-batches`.
3. Jenkins runs `kaggle kernels push -p kaggle/` (GPU T4 x2). `train.py` loads `model.pt` from the
   private dataset `fa23-bcs-044-checkpoint` and trains 5 epochs on the batch + 30,000 random `train.txt` images.
4. Jenkins polls `kaggle kernels status` (40 min timeout) and downloads `model.pt` + `metrics.json`.
5. **Gate:** new accuracy vs. `curl $APP_URL/accuracy` (0 if the app is down).
   Better → Docker build, push `:latest` and `:build-N`, replace the container, update the checkpoint, print `model deployed`.
   Not better → print `model rejected`, deploy nothing.

## Model

ImageNet-pretrained ResNet-50 (torchvision `IMAGENET1K_V2`), SGD + Nesterov, OneCycle LR, label smoothing 0.1,
mixed precision (AMP), channels-last, **DistributedDataParallel** (torchrun, one process per T4, NCCL all-reduce).
`nn.DataParallel` was measured at 0.49x on this Kaggle image, so DDP is used instead.
Images are decoded once into a local 240x240 uint8 cache; augmentation (random 224 crop, flip,
brightness) runs on the GPU, so the GPUs and not the slow /kaggle/input reads set the speed.
The first run trains 15–20 epochs on `train.txt` (the count is picked after epoch 2 so the run takes ~55 min). Epoch 1 runs on one GPU and the remaining epochs on two (DDP), so a single run
gives the 1-GPU vs 2-GPU epoch times (`training_log.json`). Accuracy = top-1 on `test.txt`.

## API

```
GET  /accuracy  -> {"accuracy": 0.83, "model_version": "build-0", "trained_on_batch": "none",
                    "gpus": 2, "train_minutes": 52.3, "student_id": "FA23-BCS-044"}
POST /predict   (multipart, field "image") -> {"label": "apple_pie", "confidence": 0.93}
```
