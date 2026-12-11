import { useState } from "react";
import { useDashboardState } from "./useDashboardState";
import PerformanceDashboard from "../components/PerformanceDashboard";
import { Bars, ResourceState, Table } from "./researchShared";
import { comparable, fmt, modelNames, useCopy, useResearch } from "./researchData";

const formDefaults = { device: "cpu", model: "resnet18", cpu_threads: 1, batch_size: 1, sample_count: 8,
  warmups: 1, repeats: 3, profile: true, sample_energy: false };

export default function HpcDashboard() {
  const t = useCopy();
  const { language, hardware, benchmark, reports } = useDashboardState();
  const history = useResearch("/api/research/history?limit=100", benchmark.active ? 2500 : 8000);
  const [settings, setSettings] = useState(formDefaults);
  const [parallel, setParallel] = useState(0.9);
  const [threads, setThreads] = useState(8);
  const [selected, setSelected] = useState("");
  const [historical, setHistorical] = useState("threads");
  const cpuOptions = hardware.data?.cpu.thread_options ?? [1];
  const records = history.data ?? [];
  const job = records.find(({ id }) => id === selected) ?? (benchmark.job?.result ? benchmark.job : records.find(({ result }) => result));
  const result = job?.result;
  const cpuJob = job?.request.device === "cpu" ? job : records.find((row) => row.request.device === "cpu" && row.result);
  const singleThread = cpuJob && (cpuJob.request.cpu_threads === 1 ? cpuJob : records.find((row) => row.request.cpu_threads === 1 && comparable(cpuJob, row, "cpu_threads")));
  const batchGroup = job ? [job, ...records.filter((row) => row.id !== job.id && comparable(job, row, "batch_size"))] : [];
  const threadGroup = singleThread ? [singleThread, ...records.filter((row) => row.id !== singleThread.id && comparable(singleThread, row, "cpu_threads"))] : [];
  const theoretical = (n) => 1 / (1 - parallel + parallel / n);
  const measuredAtN = threadGroup.find((row) => row.request.cpu_threads === threads);
  const variability = result?.variability;
  const profile = result?.profile;
  const set = (name, value) => setSettings((old) => ({ ...old, [name]: value }));
  const historyRows = reports.data?.experiments?.threads?.rows ?? [];
  const historicalCpu = historyRows.filter((row) => row.device === "cpu");

  return <div className="dash-stack">
    <section className="dash-panel">
      <h2>{t("Run a bounded scalability experiment", "ಮಿತಿಯಲ್ಲಿರುವ ವಿಸ್ತರಣಾ ಪ್ರಯೋಗ")}</h2>
      <p>{t("Change one variable between runs. Start with one CPU thread or a batch of one to create a measured baseline. GPU batch size counts images per forward pass.", "ಪ್ರತಿ ಪರೀಕ್ಷೆಯ ನಡುವೆ ಒಂದು ನಿಯತಾಂಕವನ್ನು ಬದಲಿಸಿ. ಮಾಪನದ ಆಧಾರಕ್ಕಾಗಿ ಒಂದು CPU ಥ್ರೆಡ್ ಅಥವಾ ಒಂದು ಚಿತ್ರದ ಬ್ಯಾಚ್ ಆಯ್ಕೆಮಾಡಿ.")}</p>
      <form className="research-form" onSubmit={(event) => {
        event.preventDefault();
        benchmark.run({ ...settings, cpu_threads: settings.device === "cpu" ? settings.cpu_threads : 1 });
      }}>
        <label>{t("Device", "ಸಾಧನ")}<select value={settings.device} onChange={(event) => set("device", event.target.value)}><option value="cpu">CPU</option><option value="cuda" disabled={!hardware.data?.cuda_available}>CUDA</option></select></label>
        <label>{t("Model", "ಮಾದರಿ")}<select value={settings.model} onChange={(event) => set("model", event.target.value)}>{Object.entries(modelNames).map(([id, name]) => <option key={id} value={id} disabled={!hardware.data?.models.find((item) => item.id === id)?.available}>{name}</option>)}</select></label>
        <label>{t("CPU threads", "CPU ಥ್ರೆಡ್‌ಗಳು")}<select value={settings.device === "cpu" ? settings.cpu_threads : 1} disabled={settings.device !== "cpu"} onChange={(event) => set("cpu_threads", +event.target.value)}>{cpuOptions.map((n) => <option key={n}>{n}</option>)}</select></label>
        <label>{t("Images per batch", "ಪ್ರತಿ ಬ್ಯಾಚ್‌ನ ಚಿತ್ರಗಳು")}<select value={settings.batch_size} onChange={(event) => set("batch_size", +event.target.value)}>{[1, 2, 4, 8, 16, 32].map((n) => <option key={n}>{n}</option>)}</select></label>
        <label>{t("Workload images", "ಒಟ್ಟು ಚಿತ್ರಗಳು")}<input type="number" min={1} max={256} required value={settings.sample_count} onChange={(event) => set("sample_count", +event.target.value)} /></label>
        <label>{t("Repeats", "ಸುತ್ತುಗಳು")}<input type="number" min={1} max={10} required value={settings.repeats} onChange={(event) => set("repeats", +event.target.value)} /></label>
        <label className="research-check"><input type="checkbox" checked={settings.profile} onChange={(event) => set("profile", event.target.checked)} />{t("Separate timing profile", "ಪ್ರತ್ಯೇಕ ಸಮಯದ ಮಾಪನ")}</label>
        <label className="research-check"><input type="checkbox" checked={settings.sample_energy} onChange={(event) => set("sample_energy", event.target.checked)} />{t("Sample board power", "ವಿದ್ಯುತ್ ಮಾದರಿ")}</label>
        <button className="dash-button" disabled={benchmark.active || benchmark.submitting || !hardware.data?.models.some((model) => model.id === settings.model && model.available)}>{t("Run experiment", "ಪ್ರಯೋಗ ನಡೆಸಿ")}</button>
      </form>
      {(benchmark.error || benchmark.job?.error) && <p role="alert">{benchmark.error || benchmark.job.error}</p>}
      {settings.device === "cuda" && <p>{t("Available VRAM", "ಲಭ್ಯ VRAM")} {Number.isFinite(hardware.data?.gpu?.available_memory_bytes) ? `${fmt(hardware.data.gpu.available_memory_bytes / 2 ** 20)} MiB` : t("N/A · NVIDIA free-memory sensor unavailable", "N/A · ಮೆಮೊರಿ ಸಂವೇದಕ ಲಭ್ಯವಿಲ್ಲ")}. {t("CUDA allocation failures are isolated to the worker. Retry with a smaller batch.", "CUDA ಮೆಮೊರಿ ಸಾಲದಿದ್ದರೆ ಚಿಕ್ಕ ಬ್ಯಾಚ್ ಬಳಸಿ.")}</p>}
    </section>
    <section className="dash-panel">
      <h2>{t("Measured experiment results", "ಮಾಪಿತ ಪ್ರಯೋಗ ಫಲಿತಾಂಶಗಳು")}</h2>
      <ResourceState {...history} />
      <label>{t("Run", "ಪರೀಕ್ಷೆ")} <select value={selected} onChange={(event) => setSelected(event.target.value)}><option value="">{t("Latest result", "ಇತ್ತೀಚಿನ ಫಲಿತಾಂಶ")}</option>{records.filter((row) => row.result).map((row) => <option key={row.id} value={row.id}>{new Date(row.timestamp).toLocaleString()} · {row.request.device.toUpperCase()} · {row.request.cpu_threads}t · B{row.request.batch_size}</option>)}</select></label>
      <h3>{t("Comparable CPU thread runs", "ಹೋಲಿಸಬಹುದಾದ CPU ಥ್ರೆಡ್ ಪರೀಕ್ಷೆಗಳು")}</h3>
      {!singleThread && <p>{t("N/A · a compatible single-thread baseline is required.", "N/A · ಹೊಂದುವ ಒಂದು ಥ್ರೆಡ್‌ನ ಆಧಾರ ಬೇಕು.")}</p>}
      <Table columns={[t("Threads", "ಥ್ರೆಡ್‌ಗಳು"), "s", "img/s", t("Speedup", "ವೇಗವರ್ಧನೆ"), t("Efficiency", "ದಕ್ಷತೆ")]} rows={threadGroup.map((row) => {
        const speedup = singleThread.result.total_time_seconds / row.result.total_time_seconds;
        return [row.request.cpu_threads, fmt(row.result.total_time_seconds), fmt(row.result.throughput_images_per_second), `${fmt(speedup)}×`, `${fmt(100 * speedup / row.request.cpu_threads)}%`];
      })} />
      <h3>{t("Comparable single-image and batched runs", "ಒಂದು ಚಿತ್ರ ಮತ್ತು ಬ್ಯಾಚ್‌ನ ಹೋಲಿಕೆ")}</h3>
      <p>{t("ms/image is amortized over processed images. GPU reserved and allocated memory are PyTorch allocator measurements.", "ms/ಚಿತ್ರವು ಒಟ್ಟು ಸಮಯದ ಸರಾಸರಿ. GPU ಮೆಮೊರಿ ಅಳತೆ PyTorch ನಿಂದ ಬಂದಿದೆ.")}</p>
      <Table columns={[t("Batch", "ಬ್ಯಾಚ್"), "s", "ms/image", "img/s", "RSS MiB", "CUDA MiB", "Reserved MiB"]} rows={batchGroup.map(({ request, result: item }) => [request.batch_size, fmt(item.total_time_seconds), fmt(item.avg_latency_ms_per_image), fmt(item.throughput_images_per_second), fmt(item.peak_cpu_ram_mb), fmt(item.peak_gpu_memory_mb), fmt(item.peak_gpu_reserved_mib)])} />
      <h3>{t("Repeat variability (seconds)", "ಸುತ್ತುಗಳ ವ್ಯತ್ಯಾಸ (ಸೆಕೆಂಡ್‌ಗಳು)")}</h3>
      <Table columns={["n", "Min", "Max", "Mean", "Median", "Sample SD", "Sample variance (s²)", "CV %"]} rows={variability ? [[variability.count, ...["min_seconds", "max_seconds", "mean_seconds", "median_seconds", "sample_standard_deviation_seconds", "variance_seconds_squared", "coefficient_of_variation_percent"].map((key) => fmt(variability[key], 4))]] : []} />
      {!variability && <p>{t("N/A · run an experiment with repeats. Sample deviation requires at least two repeats.", "N/A · ಕನಿಷ್ಠ ಎರಡು ಸುತ್ತುಗಳ ಮಾಪನ ಬೇಕು.")}</p>}
      <h3>{t("Separate synchronized profile", "ಪ್ರತ್ಯೇಕ ಸಮಕಾಲಿಕ ಪ್ರೊಫೈಲ್")}</h3>
      <p>{t("Decoding and transforms cover the full workload. Transfer, forward pass, output copy and post-processing cover one diagnostic batch. Its wall time includes synchronization overhead.", "ಡಿಕೋಡಿಂಗ್ ಸಂಪೂರ್ಣ ಕೆಲಸಕ್ಕೆ ಸೇರಿದೆ. ಉಳಿದ ಸಮಯಗಳು ಒಂದು ಬ್ಯಾಚ್‌ನ ಪ್ರತ್ಯೇಕ ಮಾಪನಗಳು.")}</p>
      <Table columns={["Prep images", "Decode ms", "Transform ms", "Profile images", "H2D ms", "Forward ms", "D2H ms", "Post ms", "Batch wall ms"]} rows={profile ? [[profile.preparation_images, fmt(profile.decode_and_dataset_ms), fmt(profile.transform_ms), profile.images, ...["cpu_to_gpu_ms", "forward_ms", "gpu_to_cpu_ms", "postprocessing_ms", "profile_batch_wall_ms"].map((key) => fmt(profile[key]))]] : []} />
    </section>
    <section className="dash-panel">
      <h2>{t("Amdahl’s Law (theoretical)", "ಅಮ್ಡಾಲ್ ನಿಯಮ (ಸೈದ್ಧಾಂತಿಕ)")}</h2>
      <p>S(N) = 1 / [(1 − P) + P/N]. {t("The serial fraction limits speedup as CPU threads increase.", "ಥ್ರೆಡ್‌ಗಳು ಹೆಚ್ಚಿದರೂ ಕ್ರಮಿಕ ಭಾಗ ವೇಗವರ್ಧನೆಯನ್ನು ಮಿತಿಗೊಳಿಸುತ್ತದೆ.")}</p>
      <div className="research-form">
        <label>{t("Parallelizable fraction", "ಸಮಾನಾಂತರ ಭಾಗ")} {fmt(parallel, 2)}<input type="range" min="0" max="1" step=".01" value={parallel} onChange={(event) => setParallel(+event.target.value)} /></label>
        <label>{t("CPU processing units", "CPU ಥ್ರೆಡ್‌ಗಳು")} {threads}<input type="range" min="1" max="32" value={threads} onChange={(event) => setThreads(+event.target.value)} /></label>
      </div>
      <Bars unit="×" points={[
        { label: t("Theoretical", "ಸೈದ್ಧಾಂತಿಕ"), value: theoretical(threads) },
        { label: t("Ideal linear", "ಆದರ್ಶ"), value: threads },
        { label: t("Measured compatible CPU", "ಹೊಂದುವ CPU ಮಾಪನ"), value: measuredAtN ? singleThread.result.total_time_seconds / measuredAtN.result.total_time_seconds : null },
      ]} />
    </section>
    <section className="dash-panel">
      <h2>{t("Historical CPU parallel efficiency", "ಉಳಿಸಿದ CPU ದಕ್ಷತೆ")}</h2>
      <Table columns={[t("Threads", "ಥ್ರೆಡ್‌ಗಳು"), t("Batch", "ಬ್ಯಾಚ್"), "s", "img/s", "Speedup ×", "Efficiency %"]} rows={historicalCpu.map((row) => {
        const baseline = historicalCpu.find((other) => other.batch_size === row.batch_size && other.cpu_threads === 1 && other.sample_count === row.sample_count && other.repeats === row.repeats);
        const speedup = baseline && baseline.total_time_seconds / row.total_time_seconds;
        return [row.cpu_threads, row.batch_size, fmt(row.total_time_seconds), fmt(row.throughput_images_per_second), fmt(speedup), fmt(100 * speedup / row.cpu_threads)];
      })} />
      <label>{t("Saved experiment", "ಉಳಿಸಿದ ಪ್ರಯೋಗ")} <select value={historical} onChange={(event) => setHistorical(event.target.value)}><option value="threads">{t("CPU thread scaling", "CPU ಥ್ರೆಡ್ ವಿಸ್ತರಣೆ")}</option><option value="scalability">{t("GPU batch scaling", "GPU ಬ್ಯಾಚ್ ವಿಸ್ತರಣೆ")}</option></select></label>
      <PerformanceDashboard key={historical} language={language} initialExperiment={historical} />
    </section>
  </div>;
}

