import { useState } from "react";
import { useDashboardState } from "./useDashboardState";
import { Bars, ResourceState, Table } from "./researchShared";
import { comparable, fmt, modelNames, useCopy, useResearch } from "./researchData";

export function HardwareMonitoringDashboard() {
  const t = useCopy();
  const { benchmark } = useDashboardState();
  const telemetry = useResearch("/api/research/telemetry", 2500, 20);
  const [series, setSeries] = useState("cpu");
  const data = telemetry.data;
  const metric = { cpu: (sample) => sample.cpu_percent, gpu: (sample) => sample.gpu?.utilization_percent,
    ram: (sample) => sample.ram_percent };
  return <div className="dash-stack">
    <section className="dash-panel">
      <h2>{t("Live system-wide measurements", "ವ್ಯವಸ್ಥೆಯ ನೇರ ಮಾಪನಗಳು")}</h2>
      <p>{t("Polls after each 2.5 s pause. CPU utilization is calculated between samples. NVIDIA readings describe the whole GPU.", "ಪ್ರತಿ 2.5 ಸೆಕೆಂಡ್ ವಿರಾಮದ ನಂತರ ಮಾಪನ. CPU ಬಳಕೆ ಮಾದರಿಗಳ ನಡುವಿನದ್ದು; GPU ಮಾಪನವು ಸಂಪೂರ್ಣ ಸಾಧನದ್ದು.")}</p>
      <ResourceState {...telemetry} />
      <Table columns={[t("Signal", "ಮಾಪನ"), t("Latest", "ಇತ್ತೀಚಿನದು")]} rows={[
        [t("CPU utilization (%)", "CPU ಬಳಕೆ (%)"), fmt(data?.cpu_percent)],
        [t("RAM usage (%)", "RAM ಬಳಕೆ (%)"), fmt(data?.ram_percent)],
        ["RAM MiB", data ? `${fmt(data.ram_used_bytes / 2 ** 20)} / ${fmt(data.ram_total_bytes / 2 ** 20)}` : "N/A"],
        [t("GPU utilization (%)", "GPU ಬಳಕೆ (%)"), fmt(data?.gpu?.utilization_percent)],
        ["VRAM MiB", data?.gpu ? `${fmt(data.gpu.used_mib)} / ${fmt(data.gpu.total_mib)}` : "N/A"],
        [t("GPU temperature (°C)", "GPU ತಾಪಮಾನ (°C)"), fmt(data?.gpu?.temperature_c)],
        [t("GPU power (W)", "GPU ಶಕ್ತಿ (W)"), fmt(data?.gpu?.power_w)],
        [t("Benchmark status", "ಪರೀಕ್ಷೆಯ ಸ್ಥಿತಿ"), benchmark.job?.state ?? (benchmark.active ? "N/A" : t("Idle", "ನಿಷ್ಕ್ರಿಯ"))],
      ]} />
      <p>{t("N/A indicates an unsupported or unavailable sensor, an ambiguous NVIDIA device, or a first CPU sample.", "N/A ಎಂದರೆ ಸಂವೇದಕ ಲಭ್ಯವಿಲ್ಲ ಅಥವಾ ಇದು ಮೊದಲ CPU ಮಾದರಿ.")}</p>
    </section>
    <section className="dash-panel">
      <h2>{t("Logical processor utilization", "ತಾರ್ಕಿಕ ಸಂಸ್ಕಾರಕ ಬಳಕೆ")}</h2>
      <Bars max={100} unit="%" points={(data?.logical_processor_percent ?? []).map((value, i) => ({ label: `CPU ${i + 1}`, value }))} />
    </section>
    <section className="dash-panel">
      <h2>{t("Last 20 samples", "ಕೊನೆಯ 20 ಮಾದರಿಗಳು")}</h2>
      <label>{t("Series", "ಮಾಪನ ಸರಣಿ")} <select value={series} onChange={(event) => setSeries(event.target.value)}><option value="cpu">CPU</option><option value="gpu">GPU</option><option value="ram">RAM</option></select></label>
      <Bars max={100} unit="%" points={telemetry.samples.map((sample) => ({ label: new Date(sample.timestamp).toLocaleTimeString(), value: metric[series](sample) }))} />
    </section>
  </div>;
}

export function EnergyDashboard() {
  const t = useCopy();
  const { hardware, benchmark } = useDashboardState();
  const telemetry = useResearch("/api/research/telemetry", 4000);
  const history = useResearch("/api/research/history?limit=100", benchmark.active ? 2500 : 8000);
  const [images, setImages] = useState(8);
  const [model, setModel] = useState("resnet18");
  const gpu = telemetry.data?.gpu;
  const available = Boolean(hardware.data?.cuda_available);
  const records = history.data ?? [];
  const candidates = records.filter((job) => job.result && job.request.model === model && job.request.sample_count === images);
  const cpu = candidates.find((job) => job.request.device === "cpu" && candidates.some((other) => comparable(job, other, "device")));
  const cuda = cpu && candidates.find((job) => comparable(cpu, job, "device"));
  const memoryKnown = cuda && Number.isFinite(gpu?.free_mib) && Number.isFinite(cuda.result.peak_gpu_reserved_mib)
    && gpu.name === cuda.result.hardware?.gpu?.name;
  const gpuFits = memoryKnown && gpu.free_mib >= cuda.result.peak_gpu_reserved_mib;
  const recommend = cpu && cuda && telemetry.data && (!available || memoryKnown) &&
    (available && gpuFits && cuda.result.total_time_seconds < cpu.result.total_time_seconds ? "GPU" : "CPU");
  const energyRuns = records.filter((job) => job.result?.energy);

  return <div className="dash-stack">
    <section className="dash-panel">
      <h2>{t("Measured board power and energy", "ಮಾಪಿತ ವಿದ್ಯುತ್ ಮತ್ತು ಶಕ್ತಿ")}</h2>
      <ResourceState {...telemetry} />
      <p>NVIDIA GPU · {fmt(gpu?.power_w)} W. {t("CPU package power is N/A because this interface does not expose a supported counter.", "ಈ ಸಂವೇದಕದಲ್ಲಿ CPU ವಿದ್ಯುತ್ ಮಾಪನ ಲಭ್ಯವಿಲ್ಲ.")}</p>
      <p>{t("GPU energy integrates board-wide samples across the timed repeat windows. Each repeat needs at least two interior samples and readings on either side. Short runs may show N/A. CPU/GPU energy comparison is unavailable without equivalent sensors.", "GPU ಶಕ್ತಿ ಸಮಯದ ಸುತ್ತುಗಳ ವಿದ್ಯುತ್ ಮಾದರಿಗಳನ್ನು ಬಳಸುತ್ತದೆ. ಚಿಕ್ಕ ಸುತ್ತುಗಳು N/A ತೋರಿಸಬಹುದು. CPU/GPU ಶಕ್ತಿಯ ಹೋಲಿಕೆಗೆ ಸಮಾನ ಸಂವೇದಕಗಳು ಬೇಕು.")}</p>
      <a className="dash-button" href="#/hpc-scalability">{t("Configure a power-sampled run", "ವಿದ್ಯುತ್ ಮಾದರಿ ಪ್ರಯೋಗ ಸಿದ್ಧಪಡಿಸಿ")}</a>
      <Table columns={[t("Run", "ಪರೀಕ್ಷೆ"), "W", "J", "J/image", "images/J", t("Scope or reason", "ವ್ಯಾಪ್ತಿ ಅಥವಾ ಕಾರಣ")]} rows={energyRuns.map(({ timestamp, request, result }) => [
        `${request.device.toUpperCase()} · ${new Date(timestamp).toLocaleString()}`, fmt(result.energy.mean_watts),
        fmt(result.energy.joules), fmt(result.energy.joules_per_image, 4), fmt(result.energy.images_per_joule),
        result.energy.reason ?? result.energy.scope,
      ])} />
    </section>
    <section className="dash-panel">
      <h2>{t("Device recommendation", "ಸಾಧನ ಶಿಫಾರಸು")}</h2>
      <ResourceState {...history} />
      <div className="research-form">
        <label>{t("Workload images", "ಒಟ್ಟು ಚಿತ್ರಗಳು")}<input type="number" min={1} max={256} value={images} onChange={(event) => setImages(+event.target.value)} /></label>
        <label>{t("Model", "ಮಾದರಿ")}<select value={model} onChange={(event) => setModel(event.target.value)}>{Object.entries(modelNames).map(([id, label]) => <option value={id} key={id}>{label}</option>)}</select></label>
      </div>
      {cpu && cuda && <Table columns={[t("Device", "ಸಾಧನ"), "s", "img/s", "GPU reserved MiB"]} rows={[cpu, cuda].map(({ request, result }) => [request.device.toUpperCase(), fmt(result.total_time_seconds), fmt(result.throughput_images_per_second), fmt(result.peak_gpu_reserved_mib)])} />}
      <p><strong>{recommend || "N/A"}</strong> · {recommend ? (recommend === "GPU" ? t("Matching GPU run was faster and its reserved peak fits the current free-VRAM reading.", "GPU ಸಮಯ ಕಡಿಮೆ ಮತ್ತು ಪ್ರಸ್ತುತ ಮೆಮೊರಿ ಸಾಕಾಗಿದೆ.") :
        !available ? t("CUDA is currently unavailable.", "CUDA ಈಗ ಲಭ್ಯವಿಲ್ಲ.") :
          !gpuFits ? t("Current free VRAM cannot cover the measured reserved GPU peak.", "ಅಳೆಯಲಾದ GPU ಮೆಮೊರಿಗೆ ಈಗಿನ ಖಾಲಿ VRAM ಸಾಕಾಗುವುದಿಲ್ಲ.") :
            t("Matching CPU run completed in less or equal time.", "CPU ಪ್ರಯೋಗ ಕಡಿಮೆ ಅಥವಾ ಸಮಾನ ಸಮಯದಲ್ಲಿ ಪೂರ್ಣಗೊಂಡಿತು.")) :
        t("A compatible pair with this exact image count and current memory telemetry is required.", "ಇದೇ ಚಿತ್ರಸಂಖ್ಯೆಯ ಹೊಂದುವ ಮಾಪನ ಜೋಡಿ ಮತ್ತು ಪ್ರಸ್ತುತ ಮೆಮೊರಿ ಮಾಹಿತಿ ಬೇಕು.")}</p>
      <p>{t("Based on observed time, throughput and memory. Comparable CPU energy is unavailable. No test is started automatically.", "ಮಾಪಿತ ಸಮಯ, ಸಂಸ್ಕರಣಾ ದರ ಮತ್ತು ಮೆಮೊರಿಯನ್ನು ಬಳಸಲಾಗಿದೆ. CPU ಶಕ್ತಿ ಹೋಲಿಕೆ ಲಭ್ಯವಿಲ್ಲ.")}</p>
    </section>
  </div>;
}

