# Skin Lesion AI

Skin Lesion AI is a research and education platform for seven-class dermoscopic image classification, Grad-CAM visualization, and CPU/CUDA inference experiments. It combines a React/Vite dashboard, a FastAPI backend, PyTorch/TorchVision models, and SQLite benchmark history. The English and Kannada interface retains the original project identity.

## Dashboards

| Dashboard | Purpose |
| --- | --- |
| Overview | Model readiness, detected hardware, and saved evaluation and performance summaries |
| Skin Lesion Classification | Scores, Grad-CAM, and unvalidated image-quality heuristics |
| CPU vs GPU Benchmark | Bounded independent runs, matched references, and saved experimental reports |
| HPC Scalability | CPU thread and batch experiments, timing profile, variability, and interactive Amdahl model |
| Real-Time Hardware Monitoring | Bounded system-wide CPU, RAM, and supported NVIDIA sensor history |
| Model Evaluation and Prediction Consistency | Held-out and validation results, learning curves, class metrics, and FP32 CPU/CUDA agreement |
| Energy Analysis and Device Recommendation | Sampled board energy where available and recommendations from compatible time and memory measurements |
| Benchmark History | Persisted jobs, filters, compatible comparisons, and CSV downloads |
| Research Reports and Export | Printable research report with browser Save as PDF |
| System Information | Hardware detection and checkpoint availability |

The React application calls FastAPI over HTTP. FastAPI validates uploads and serves classification and reports. Live benchmarks run in a separate cancellable process, and SQLite retains job state and measured results. The tested screenshots use synthetic input for classification.

[Overview](docs/stage1.5-browser-verification/01-overview.png) · [Classification](docs/stage1.5-browser-verification/02-classification.png) · [CPU/GPU Benchmark](docs/stage1.5-browser-verification/03-cpu-gpu-benchmark.png) · [System Information](docs/stage1.5-browser-verification/04-system-information.png)

[Stage 2 HPC dashboard](docs/final-browser-verification/01-hpc-scalability.png) ? [Stage 5 history](docs/final-browser-verification/02-benchmark-history.png) ? [Example research PDF](docs/final-browser-verification/Skin-Lesion-AI-research-report.pdf)

## Run locally

Python 3.10+, Node 20.19+ or 22.12+, and npm are required. CPU runs use CPU Torch wheels. CUDA requires a supported NVIDIA GPU, driver and matching CUDA-enabled PyTorch/TorchVision wheels. NVIDIA telemetry uses the installed NVIDIA utility. Validate your environment before replacing an existing working installation.

For a fresh Windows checkout, create a virtual environment and install `backend/requirements.txt` with its Python. Use `backend/requirements-dev.txt` for tests and `backend/requirements-ml.txt` for offline evaluation/plotting. Run `npm ci` once inside `frontend`.

Place previously trained trusted checkpoints in `artifacts/models/`:

- `resnet18_transfer_best.pth` for upload classification and Grad-CAM
- `baseline_cnn_best.pth` and `baseline_cnn_class_weighted_best.pth` for optional benchmark models

For live benchmark runs, supply HAM10000 dermoscopic images in `data/raw/ham10000/images/` and the existing split manifests in `data/splits/`. The checkpoint and image corpus are distributed separately under their applicable terms. Preserve the original lesion-level splits to reproduce historical experiment populations. Uploaded classification does not require the dataset.

From the project root, use two PowerShell terminals:

```powershell
# Terminal 1
$env:PYTHONPATH = (Join-Path (Get-Location) 'backend')
& ./venv/Scripts/python.exe -B -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 2
Set-Location frontend
npm.cmd run dev -- --host 127.0.0.1
```

Open the local URL Vite prints. The default API URL is `http://127.0.0.1:8000`. The project handles research data and uploaded images locally. Deployments beyond loopback need access controls before accepting real uploads.

## Research methodology and verified historical results

HAM10000 contains 10,015 images and 7,470 lesion groups. The supplied workflow stratifies at lesion level. ResNet-18 led the shared validation comparison at 81.40% accuracy and 65.03% macro F1. On the separate 1,502-image held-out evaluation the saved report records 81.76% accuracy, 66.24% macro F1 and 63.90% macro recall. Melanoma recall was 54.49% and dermatofibroma recall 35.00% on that split. The class distribution is imbalanced. The results do not establish clinical reliability.

Timed repeats include transfer of preprocessed batches and FP32 model forward execution. CUDA synchronization bounds elapsed time. A separate diagnostic profile includes synchronization and is displayed alongside decoding and transform time without adding incompatible scopes. GPU batch size counts images per forward pass. Amortized milliseconds per image describe a batch workload. They are distinct from single-request latency.

The saved batch-1 ResNet-18 inference run processed 64 images per repeat and measured 41.33 img/s on CPU and 194.34 img/s on an RTX 3050 Laptop GPU. These figures describe that historical workload. The original report rows reside in `artifacts/reports/`.

- CPU thread speedup = matching one-thread time / parallel time.
- Parallel efficiency = speedup / thread count × 100%.
- Amdahl speedup = 1 / [(1 − P) + P/N] for theoretical CPU processing units.
- GPU energy integrates sampled board watts over timed windows. Unsupported sensors and under-sampled runs show N/A. CPU package energy and comparable CPU/GPU energy are unavailable through the implemented sensors.
- Repetition variability reports sample variance and sample standard deviation when at least two repeats exist. The project does not estimate unsupported latency percentiles.

## Repository structure and checks

- `frontend/src/dashboard/` contains the dashboard shell and views.
- `backend/app/` contains API routes and runtime services.
- `backend/tests/` contains regression and research checks.
- `ml/` contains preprocessing, model definitions, training, evaluation and benchmark workers.
- `artifacts/reports/` contains small aggregate research outputs.
- `docs/` contains verified screenshots and supporting documentation.

Run `python -m pytest backend/tests` from the root with the prepared environment, and `npm run lint` and `npm run build` from `frontend`. Benchmark and prediction integration tests require the data and checkpoints listed above. Future work can extend calibrated uncertainty, external evaluation, and independently calibrated energy monitoring.
