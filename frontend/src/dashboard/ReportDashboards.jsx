import { useState } from "react";
import { API_BASE_URL } from "../api/config";
import { useDashboardState } from "./useDashboardState";
import { Bars, ResourceState, Table } from "./researchShared";
import { comparable, fmt, modelNames, pct, useCopy, useResearch } from "./researchData";

const csvUrl = (id) => `${API_BASE_URL}/api/research/history.csv${id ? `?job_id=${encodeURIComponent(id)}` : ""}`;

export function BenchmarkHistoryDashboard() {
  const t = useCopy();
  const { benchmark } = useDashboardState();
  const [page, setPage] = useState(0);
  const history = useResearch(`/api/research/history?limit=50&offset=${page * 50}`, benchmark.active ? 3000 : 0);
  const [search, setSearch] = useState("");
  const [device, setDevice] = useState("");
  const [status, setStatus] = useState("");
  const [sort, setSort] = useState("time");
  const [first, setFirst] = useState("");
  const [second, setSecond] = useState("");
  const records = history.data ?? [];
  const pruned = records.filter((row) => (!device || row.request.device === device) && (!status || row.state === status) &&
    [row.id, row.request.model, modelNames[row.request.model], row.timestamp, row.result?.hardware?.gpu?.name,
      row.result?.hardware?.cpu?.model].join(" ").toLowerCase().includes(search.trim().toLowerCase()));
  const rows = [...pruned].sort((a, b) => sort === "throughput" ? (b.result?.throughput_images_per_second ?? -1) - (a.result?.throughput_images_per_second ?? -1) : b.timestamp.localeCompare(a.timestamp));
  const left = records.find((job) => job.id === first);
  const right = records.find((job) => job.id === second);
  const match = left && right && comparable(left, right, "device");

  return <div className="dash-stack">
    <section className="dash-panel">
      <h2>{t("Persisted live benchmark history", "ಉಳಿಸಿದ ನೇರ ಪರೀಕ್ಷೆಗಳ ಇತಿಹಾಸ")}</h2>
      <ResourceState {...history} />
      <div className="research-form">
        <label>{t("Search this page", "ಈ ಪುಟದಲ್ಲಿ ಹುಡುಕಿ")}<input type="search" value={search} onChange={(event) => setSearch(event.target.value)} /></label>
        <label>{t("Device", "ಸಾಧನ")}<select value={device} onChange={(event) => setDevice(event.target.value)}><option value="">{t("All", "ಎಲ್ಲ")}</option><option value="cpu">CPU</option><option value="cuda">GPU</option></select></label>
        <label>{t("Status", "ಸ್ಥಿತಿ")}<select value={status} onChange={(event) => setStatus(event.target.value)}><option value="">{t("All", "ಎಲ್ಲ")}</option>{["succeeded", "failed", "cancelled", "running", "cancelling", "interrupted"].map((item) => <option key={item}>{item}</option>)}</select></label>
        <label>{t("Sort this page", "ಈ ಪುಟವನ್ನು ಕ್ರಮಗೊಳಿಸಿ")}<select value={sort} onChange={(event) => setSort(event.target.value)}><option value="time">{t("Newest", "ಇತ್ತೀಚಿನದು")}</option><option value="throughput">{t("Throughput", "ಸಂಸ್ಕರಣಾ ದರ")}</option></select></label>
        <a className="dash-button" download href={csvUrl()}>{t("CSV · latest 200", "CSV · ಇತ್ತೀಚಿನ 200")}</a>
      </div>
      <Table columns={[t("Date and time", "ದಿನಾಂಕ ಮತ್ತು ಸಮಯ"), t("Model", "ಮಾದರಿ"), t("Device", "ಸಾಧನ"), t("Threads", "ಥ್ರೆಡ್‌ಗಳು"), t("Batch", "ಬ್ಯಾಚ್"), t("Images", "ಚಿತ್ರಗಳು"), "s", "img/s", "GPU ×", t("Status", "ಸ್ಥಿತಿ"), "CSV"]} rows={rows.map((job) => [
        new Date(job.timestamp).toLocaleString(), modelNames[job.request.model], job.request.device.toUpperCase(),
        job.request.cpu_threads, job.request.batch_size, job.request.sample_count, fmt(job.result?.total_time_seconds),
        fmt(job.result?.throughput_images_per_second), fmt(job.gpu_speedup), job.state,
        <a download href={csvUrl(job.id)}>{t("Download", "ಡೌನ್‌ಲೋಡ್")}</a>,
      ])} />
      <div className="dash-actions">
        <button className="dash-button dash-secondary" disabled={page === 0} onClick={() => setPage(page - 1)}>{t("Previous", "ಹಿಂದಿನದು")}</button>
        <span>{t("Page", "ಪುಟ")} {page + 1}</span>
        <button className="dash-button dash-secondary" disabled={records.length < 50} onClick={() => setPage(page + 1)}>{t("Next", "ಮುಂದಿನದು")}</button>
      </div>
    </section>
    <section className="dash-panel">
      <h2>{t("Experiment details and comparison", "ಪ್ರಯೋಗದ ವಿವರಗಳು ಮತ್ತು ಹೋಲಿಕೆ")}</h2>
      <div className="research-form">{[[first, setFirst], [second, setSecond]].map(([id, setter], index) => (
        <label key={index}>{t("Run", "ಪ್ರಯೋಗ")} {index + 1}<select value={id} onChange={(event) => setter(event.target.value)}><option value="">{t("Choose a run", "ಪ್ರಯೋಗ ಆಯ್ಕೆಮಾಡಿ")}</option>{records.map((job) => <option key={job.id} value={job.id}>{job.request.device.toUpperCase()} · {job.request.sample_count} · {new Date(job.timestamp).toLocaleString()}</option>)}</select></label>
      ))}</div>
      {left && <dl className="research-details">
        <dt>{t("CPU", "CPU")}</dt><dd>{left.result?.hardware?.cpu?.model ?? "N/A"}</dd>
        <dt>{t("GPU", "GPU")}</dt><dd>{left.result?.hardware?.gpu?.name ?? "N/A"}</dd>
        <dt>{t("Scope", "ಮಾಪನದ ವ್ಯಾಪ್ತಿ")}</dt><dd>{left.result?.scope ?? "N/A"}</dd>
        <dt>{t("Checkpoint SHA-256", "ಚೆಕ್‌ಪಾಯಿಂಟ್ SHA-256")}</dt><dd>{left.result?.checkpoint_sha256 ?? "N/A"}</dd>
        <dt>{t("Recorded error", "ದಾಖಲಾದ ದೋಷ")}</dt><dd>{left.error ?? "N/A"}</dd>
      </dl>}
      {left && right && <p>{match ? `CPU/GPU ${fmt((left.request.device === "cpu" ? left : right).result.total_time_seconds / (left.request.device === "cuda" ? left : right).result.total_time_seconds)}×` : t("N/A · runs have different workload, provenance, device, or load conditions.", "N/A · ಪ್ರಯೋಗಗಳ ಕೆಲಸ ಅಥವಾ ಪರಿಸ್ಥಿತಿಗಳು ಹೊಂದುವುದಿಲ್ಲ.")}</p>}
    </section>
  </div>;
}

export function ResearchReportsDashboard() {
  const t = useCopy();
  const { hardware, reports } = useDashboardState();
  const history = useResearch("/api/research/history?limit=100");
  const evals = useResearch("/api/research/evaluation");
  const completed = (history.data ?? []).filter((row) => row.result);
  const latest = completed[0];
  const matched = completed.find((row) => row.reference && Number.isFinite(row.gpu_speedup));
  const historical = reports.data?.experiments?.scalability?.rows ?? [];
  const heldOut = evals.data?.evaluations.find((item) => item.split === "test");
  const profile = latest?.result.profile;
  const device = hardware.data;
  return <div className="dash-stack research-report">
    <div className="dash-actions research-print-control">
      <button className="dash-button" type="button" onClick={() => window.print()}>{t("Print / Save as PDF", "ಮುದ್ರಿಸಿ / PDF ಉಳಿಸಿ")}</button>
      <a className="dash-button dash-secondary" download href={csvUrl()}>{t("Download benchmark CSV", "ಪರೀಕ್ಷೆಯ CSV ಡೌನ್‌ಲೋಡ್")}</a>
    </div>
    <ResourceState {...history} /><ResourceState {...evals} />
    <article className="dash-stack">
      <section className="dash-panel">
        <h2>Skin Lesion AI</h2>
        <p>{t("Research & education", "ಸಂಶೋಧನೆ ಮತ್ತು ಶಿಕ್ಷಣ")} · {new Date().toLocaleDateString()}</p>
        <p>{t("Seven-class HAM10000 dermoscopic classification with ResNet-18, Grad-CAM, and matched inference benchmarks.", "ResNet-18 ಮತ್ತು Grad-CAM ಬಳಸಿ ಏಳು ವರ್ಗಗಳ HAM10000 ಸಂಶೋಧನೆ ಮತ್ತು ಹೊಂದುವ ಕಾರ್ಯಕ್ಷಮತೆ ಮಾಪನಗಳು.")}</p>
        <p>{t("Current host", "ಪ್ರಸ್ತುತ ಗಣಕ")}: {device?.cpu.model ?? "N/A"} · {device?.gpu?.name ?? "N/A"} · PyTorch {device?.torch ?? "N/A"} · CUDA {device?.cuda_version ?? "N/A"}</p>
      </section>
      <section className="dash-panel">
        <h3>{t("Live benchmark record and matched comparison", "ನೇರ ಪ್ರಯೋಗ ಮತ್ತು ಹೊಂದುವ ಹೋಲಿಕೆ")}</h3>
        {latest ? <p>{new Date(latest.timestamp).toLocaleString()} · {modelNames[latest.request.model]} · {latest.request.device.toUpperCase()} · {latest.request.sample_count} images · B{latest.request.batch_size} · {latest.request.cpu_threads} CPU threads · {latest.request.repeats} repeats · {fmt(latest.result.total_time_seconds)} s · {fmt(latest.result.throughput_images_per_second)} img/s</p> : <p>{t("N/A · no completed live record.", "N/A · ಪೂರ್ಣಗೊಂಡ ಪ್ರಯೋಗ ಲಭ್ಯವಿಲ್ಲ.")}</p>}
        {matched ? <><p>{fmt(matched.gpu_speedup)}× · {matched.request.sample_count} images · B{matched.request.batch_size} · {matched.result.scope}</p><Bars unit="img/s" points={[matched.result, matched.reference].map((item) => ({ label: item.device.toUpperCase(), value: item.throughput_images_per_second }))} /></> : <p>{t("N/A · no compatible CPU/GPU comparison.", "N/A · ಹೊಂದುವ CPU/GPU ಪ್ರಯೋಗ ಲಭ್ಯವಿಲ್ಲ.")}</p>}
        <h3>{t("Separate execution profile", "ಪ್ರತ್ಯೇಕ ಕಾರ್ಯಗತ ಸಮಯ")}</h3>
        {profile ? <Table columns={["Decoded images", "Decode ms", "Transform ms", "Profile batch", "H2D ms", "Forward ms", "D2H ms", "Post ms", "Wall ms"]} rows={[[profile.preparation_images, fmt(profile.decode_and_dataset_ms), fmt(profile.transform_ms), profile.images, ...["cpu_to_gpu_ms", "forward_ms", "gpu_to_cpu_ms", "postprocessing_ms", "profile_batch_wall_ms"].map((key) => fmt(profile[key]))]]} /> : <p>{t("N/A · latest run has no separate profile.", "N/A · ಇತ್ತೀಚಿನ ಪ್ರಯೋಗಕ್ಕೆ ಪ್ರತ್ಯೇಕ ಪ್ರೊಫೈಲ್ ಇಲ್ಲ.")}</p>}
      </section>
      <section className="dash-panel">
        <h3>{t("Historical scalability", "ಉಳಿಸಿದ ವಿಸ್ತರಣಾ ಮಾಪನಗಳು")}</h3>
        <Table columns={["Device", "Images", "Batch", "s", "img/s", "Peak allocated MiB"]} rows={historical.map((row) => [row.device.toUpperCase(), row.sample_count, row.batch_size, fmt(row.total_time_seconds), fmt(row.throughput_images_per_second), fmt(row.peak_gpu_allocated_mb)])} />
      </section>
      <section className="dash-panel">
        <h3>{t("Saved model evaluation", "ಉಳಿಸಿದ ಮಾದರಿ ಮೌಲ್ಯಮಾಪನ")}</h3>
        <Table columns={["Model", "Split", "Accuracy", "Macro F1", "Macro recall"]} rows={[
          ...(evals.data?.validation_comparison ?? []).map((item) => [item.model, "Validation", pct(item.accuracy), pct(item.macro_f1), pct(item.macro_recall_sensitivity)]),
          ...(heldOut ? [[heldOut.model, "Held-out test", pct(heldOut.metrics.accuracy), pct(heldOut.metrics.macro_f1), pct(heldOut.metrics.macro_recall_sensitivity)]] : []),
        ]} />
        <h3>{t("Method and limitations", "ವಿಧಾನ ಮತ್ತು ಮಿತಿಗಳು")}</h3>
        <p>{t("Timed runs include preprocessed tensor transfer and model execution. The diagnostic profile uses a separate synchronized batch. Saved results describe past workloads. Model results are dataset-specific and class imbalance limits minority-class interpretation.", "ಸಮಯದ ಪರೀಕ್ಷೆಗಳು ಟೆನ್ಸರ್ ವರ್ಗಾವಣೆ ಮತ್ತು ಮಾದರಿ ಚಾಲನೆಯನ್ನು ಒಳಗೊಂಡಿವೆ. ಪ್ರೊಫೈಲ್ ಪ್ರತ್ಯೇಕ ಬ್ಯಾಚ್‌ನಿಂದ ಬರುತ್ತದೆ. ಉಳಿಸಿದ ಫಲಿತಾಂಶಗಳು ಹಿಂದಿನ ಕೆಲಸದ ಮಾಪನಗಳು. ವರ್ಗ ಅಸಮತೋಲನವು ಫಲಿತಾಂಶಗಳ ಅರ್ಥೈಸುವಿಕೆಯನ್ನು ಮಿತಿಗೊಳಿಸುತ್ತದೆ.")}</p>
      </section>
    </article>
  </div>;
}

