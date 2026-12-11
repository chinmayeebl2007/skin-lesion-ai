# Implementation progress

Stages 1 and 1.5 are approved. Stages 2–6 remain pending.

## Rollback and baseline

Backup: `rollback/20261210-230325-2668`. Git discovery reported that this directory is outside a Git repository. All 19 backed-up files were verified against both the original SHA-256 hashes and the reloaded manifest. To restore reviewed source files, run PowerShell from the workspace root, read the manifest, recheck each backup hash, and copy each backup file to the matching relative path. Review additions separately before removing anything.

The baseline TestClient returned HTTP 200 for root, saved reports, CUDA health, one synthetic PNG prediction (seven probabilities and two JPEGs in a temporary directory), and a one-image batch-1 dual-device benchmark. The baseline frontend build encountered sandbox EPERM at the Windows user directory. An initial route inspection used a FastAPI internal router attribute that does not exist in this version. HTTP checks superseded that inspection.

Detected Windows build 26300, AMD64 AuthenticAMD family 23 model 96, 8 physical / 16 logical cores, approximately 15.42 GiB RAM, RTX 3050 Laptop GPU with 4 GiB VRAM and driver 566.07, Python 3.10.11, PyTorch 2.11.0+cu126, torchvision 0.26.0+cu126, CUDA 12.6, cuDNN 91002, Node 20.20.2, and npm 10.8.2. CIM access was denied. No packages installed.


## Stage 1 final baseline verification

Verified the active workspace at `<local workspace>`. The pre-change backend suite passed all 10 tests with none skipped and two existing TestClient deprecation warnings. It covered CPU-only execution, a physical CUDA job, cancellation, reference eligibility, saved reports, upload validation, seven probabilities, Grad-CAM serving, and managed image retention.

The initial sandboxed lint and build both hit Windows Node.js `EPERM` for `<local workspace>`. Outside the sandbox the production build passed. Baseline lint failed on the pre-existing `react-hooks/set-state-in-effect` issue in the App health check. The production build and backend functional tests passed before implementation.

## Stage 1.5 — Multi-Dashboard Architecture and Professional UI/UX

Skin Lesion AI retains the original name, microscope mark and favicon, and English/Kannada “Research & education” tagline. The browser tab uses the original brand name in place of the pre-change Vite placeholder `frontend`.

Overview shows readiness, checkpoint availability, detected CPU/GPU, class count, saved batch-1 measurements and their scope, and held-out evaluation values from `artifacts/reports/resnet18_test_evaluation.json`. Classification retains the upload, preview, result, seven probabilities, Grad-CAM, timing, class reference, and notices. CPU vs GPU Benchmark provides the existing live form and all three saved report families. System Information uses the existing hardware endpoint. HPC Scalability is planned for Stage 2. Real-Time Hardware Monitoring and Energy Analysis and Device Recommendation are planned for Stage 3. Model Evaluation and Prediction Consistency is planned for Stage 4. Benchmark History and Research Reports and Export are planned for Stage 5.

The shell uses hash routes, a collapsible sidebar, a mobile drawer, and shared light/dark tokens. Job polling and cancellation live above the routes. The header shows backend-reported status and accepts cancellation from any route. The browser saves only the active job ID in session storage for recovery. Selected files, preview URLs, and prediction payloads remain in memory. Request identity guards discard stale predictions when an image changes. Language, theme, and sidebar preferences have separate storage keys. The project uses the existing package set.

### Files

Modified: `IMPLEMENTATION_PROGRESS.md`, `frontend/index.html`, `frontend/src/App.jsx`, `frontend/src/App.css`, `frontend/src/index.css`, `frontend/src/api/config.js`, `frontend/src/i18n/benchmarkText.js`, `frontend/src/components/LiveBenchmark.jsx`, `frontend/src/components/LiveBenchmark.css`, `frontend/src/components/PerformanceDashboard.jsx`, and `frontend/src/components/PerformanceDashboard.css`.

Created under `frontend/src/dashboard/`: `BenchmarkDashboard.jsx`, `ClassificationDashboard.jsx`, `DashboardShell.css`, `DashboardShell.jsx`, `DashboardStateProvider.jsx`, `OverviewDashboard.jsx`, `PlannedDashboard.jsx`, `routes.js`, `SystemInformationDashboard.jsx`, `useBenchmarkJob.js`, `useClassification.js`, and `useDashboardState.js`. Also created `frontend/src/i18n/dashboardText.js`. The separate rollback manifest lists these additions.

Backend and ML source, API contracts, database schemas, datasets, splits, checkpoints, saved reports, secondary source copies, and installed dependencies were left untouched by the implementation. API checks used isolated temporary job and explanation storage. Frontend builds used a temporary output directory.

### Verification and remaining tasks

- Passed after the implementation and identity correction: frontend lint and production build. The build output was directed to a temporary folder.
- Passed: backend regression, 10 passed, 0 failed, 0 skipped. Two existing TestClient deprecation warnings remain.
- Passed: actual hardware detection and checkpoint availability, all 58 saved report rows, one-image CPU and CUDA jobs, and selection of the live CPU result as the matching GPU reference.
- Recovery is limited to a known job ID in the same browser session. A job started externally can return a busy response without a recoverable ID. Active progress uses the API's job states. The saved Overview evaluation is a dated dataset evaluation, while live benchmarks measure current workloads.
- Stage 1.5 checkpoint: later stages were pending at this point.

### Final browser acceptance on 2026-12-11

The final run in installed headless Chrome passed **11 check groups, 0 failed, 0 skipped**. The harness used the existing Python virtual environment with the workspace root and backend directory on the import path, a temporary Chrome profile, temporary SQLite and explanation directories, and dynamically assigned loopback ports. The Vite production build used a same-origin API setting and a temporary output directory. The test proxy forwarded normal requests to the real backend and injected responses only for controlled loading, error, and unavailable-state checks.

| Browser check group | Result |
|---|---|
| Ten routes, original Skin Lesion AI branding, Overview, and the System Information hardware snapshot | Passed |
| Direct navigation, browser back and forward, refresh, sidebar collapse/expand, mobile drawer, Escape dismissal with focus return, light/dark, and English/Kannada | Passed |
| Synthetic upload, original preview and result continuity across routes, seven probabilities, and loaded Grad-CAM overlay | Passed |
| All three historical performance selections, keyboard-accessible chart values, and an unavailable metric | Passed |
| Actual CPU run, cross-route monitoring, and same-tab job recovery after refresh | Passed |
| Actual CUDA run on the detected GPU and a matched CPU reference | Passed |
| Cancellation from another dashboard, confirmed by the backend | Passed |
| Exactly three benchmark submissions for three requested jobs across navigation and reload | Passed |
| Loading followed by ready status using a delayed health response | Passed |
| A failed health response, a missing report response, and unavailable CUDA using controlled proxy fixtures | Passed |
| Keyboard focus and no document-level horizontal overflow on the four functional dashboards at 390 px | Passed |

Two frontend defects were corrected and retested. Kannada still used the old subtitle key after branding was restored, so the original Kannada tagline was missing. The shared canvas in dark mode inherited a light legacy body background. The only application changes were the Kannada entry in `frontend/src/i18n/dashboardText.js` and the themed canvas background in `frontend/src/dashboard/DashboardShell.css`. Final frontend lint and build passed. The earlier browser stops included an import-path error and harness input that did not reproduce focus from a real pointer click. The final run used native pointer and Escape events for the drawer check. This was a targeted keyboard check, with no full accessibility audit or separate physical mobile-device run.

Screenshots saved under `docs/stage1.5-browser-verification/`:

- [Overview](docs/stage1.5-browser-verification/01-overview.png)
- [Classification](docs/stage1.5-browser-verification/02-classification.png)
- [CPU/GPU Benchmark](docs/stage1.5-browser-verification/03-cpu-gpu-benchmark.png)
- [System Information](docs/stage1.5-browser-verification/04-system-information.png)
- [Dark mode](docs/stage1.5-browser-verification/05-dark-mode.png)
- [Kannada](docs/stage1.5-browser-verification/06-kannada.png)
- [Mobile layout](docs/stage1.5-browser-verification/07-mobile-layout.png)
- [Mobile drawer](docs/stage1.5-browser-verification/08-mobile-navigation.png)
- [Synthetic image and Grad-CAM](docs/stage1.5-browser-verification/09-grad-cam.png)

The original project identity, backend and ML source, models, datasets, checkpoints, saved reports, and rollback backups were preserved. Stage 1.5 browser acceptance was completed before the later stages were authorized.

### Run locally

From the workspace root, use PowerShell terminal 1 to set `$env:PYTHONPATH = (Join-Path (Get-Location) 'backend')`, then run `& ./venv/Scripts/python.exe -B -m uvicorn app.main:app --host 127.0.0.1 --port 8000`. In terminal 2, enter `frontend` and run `npm.cmd run dev -- --host 127.0.0.1`. Open the localhost URL printed by Vite.

### Rollback

The source-only backup is `rollback/stage1.5-20261211-081325-5915`. The earlier Stage 1 rollback is preserved. Before editing, all 13 manifest entries were copied, hashed, and matched against both the original sources and the reloaded manifest. The backup excludes environments, dependencies, datasets, checkpoints, generated images, builds, reports, and runtime storage.

To restore, stop the dev servers, open the backup's `manifest.json`, and verify each backed-up entry against its `backup` SHA-256 hash. Copy the listed files back to their exact project-relative paths. Review the separate `plannedNewFiles` entries and remove only the Stage 1.5 additions you intend to roll back. The package manifest and Vite configuration are included as recovery context and match their pre-change hashes.


## Stages 2-6 submission integration

Verified source-only backup: `rollback/stages2-6-20261211-084712-4358`. Each hash in the manifest was checked against the source and backup before edits. To roll back, restore the manifest paths and remove only the added research modules and tests after review.

- Stage 2 activates CPU thread and CUDA batch experiments, compatible baselines, efficiency, a separate diagnostic profile, repeat statistics, and an interactive Amdahl model. Peak reserved and allocated CUDA memory come from PyTorch. Existing worker bounds and CUDA out-of-memory handling still apply.
- Stage 3 adds bounded system telemetry and optional NVIDIA board-power sampling. Boards with unsupported metrics, short or unbracketed timed windows, and CPU package power report N/A. Recommendations require measured compatible records, current CUDA availability, and free-memory evidence. No automatic workloads are launched.
- Stage 4 adds heuristic upload quality indicators, bounded FP32 prediction comparison, and separate saved validation and held-out evaluation views, including training histories and confusion matrices. No training or dataset changes were made.
- Stage 5 uses the existing SQLite jobs table for paged history, compatible comparisons, and spreadsheet-safe CSV. Browser print / Save as PDF renders a report built from available evidence.
- Stage 6 includes the integrated dashboard routes, updated root README, explicit public artifact selection, and a clean submission working tree. Tests and packaging results follow below.

The original checkpoints, splits, models, saved reports, project identity, Stage 1.5 functionality and existing secondary copies were preserved. No dependency was installed. GPU sensors may report N/A. The submission does not contain raw images, datasets, checkpoints, generated explanation images or a runtime database.

### Final verification and package

- Backend regression and research tests: 13 passed, 0 failed, 0 skipped. Two pre-existing TestClient deprecation warnings.
- Frontend lint and production build passed with the installed dependencies.
- Chrome: seven final smoke groups passed. These covered all ten routes and branding, new dashboard rendering, synthetic classification and rendered Grad-CAM, actual CPU and CUDA runs with a matching reference, history/CSV, and generation of a PDF through browser printing.
- The isolated live API check passed system telemetry, FP32 CPU/CUDA probability comparison on one synthetic image, and a two-image CUDA profile with two timed repeats and reserved/allocated memory. Both top-1 and top-3 set agreed. Maximum absolute probability difference was 1.1920928955078125e-07 on that one image. The bounded run reported energy unavailable, and no measured energy result is claimed.
- A [browser-printed research example](docs/final-browser-verification/Skin-Lesion-AI-research-report.pdf) and final browser screenshots are provided under the same directory. The example contains local verification measurements and preserved historical research rows.
- The active root has no Git repository. The verified public submission repository is `github-submission/Skin-Lesion-AI`, with no configured remote. It contains explicitly selected sources, manifests, documentation, screenshots and aggregate reports. Machine-local path fields were sanitized in the copied aggregate JSON and progress file. The originals were kept. The exact committed paths and blob sizes are recorded beside the submission repository in `verified-files.tsv`.
- Limits: Windows CPU package energy is unavailable through the implemented sensors. GPU joules require supported board-power readings and enough samples, so a short smoke test cannot validate a non-N/A result. GPU batch testing is manually bounded rather than an automated memory limit search. CSV history filtering applies to the current page; the bulk export covers the latest 200 by default. Kannada dashboard controls are translated, while some technical headings and backend messages remain English. No exhaustive browser accessibility or long-workload sweep was performed.
