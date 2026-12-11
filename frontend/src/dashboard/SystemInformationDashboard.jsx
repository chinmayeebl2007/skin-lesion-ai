import { RefreshCw } from "lucide-react";
import { dashboardText } from "../i18n/dashboardText";
import { useDashboardState } from "./useDashboardState";

function Details({ title, rows, unavailable }) {
  return (
    <section className="dash-panel">
      <h2>{title}</h2>
      <dl className="dash-details">
        {rows.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value ?? unavailable}</dd></div>)}
      </dl>
    </section>
  );
}

const gib = (bytes) => bytes == null ? "—" : `${(bytes / 2 ** 30).toFixed(2)} GiB`;
const modelLabels = { baseline: "Baseline CNN", weighted: "Class-weighted CNN", resnet18: "ResNet-18" };

export default function SystemInformationDashboard() {
  const { language, hardware } = useDashboardState();
  const t = dashboardText[language];
  const { data, error, loading, refresh } = hardware;

  return (
    <div className="dash-stack">
      <div className="dash-toolbar">
        <p>{t.snapshot}</p>
        <button className="dash-button dash-secondary" onClick={refresh} disabled={loading}>
          <RefreshCw size={16} />{t.refresh}
        </button>
      </div>
      {loading && <p role="status">{t.loading}</p>}
      {error && <p className="dash-alert" role="alert">{t.error} {error}</p>}
      {data && (
        <div className="dash-overview-grid">
          <Details title={t.hardware} unavailable={t.unavailable} rows={[
            ["CPU", data.cpu.model], [t.cores, `${data.cpu.physical_cores ?? "—"} / ${data.cpu.logical_cores ?? "—"}`],
            [t.threads, data.cpu.thread_options.join(", ")],
            ["MHz", data.cpu.frequency_mhz?.toFixed(0)],
            [t.ram, `${gib(data.ram.available_bytes)} / ${gib(data.ram.total_bytes)}`],
            ["GPU", data.gpu?.name], [t.vram, `${gib(data.gpu?.available_memory_bytes)} / ${gib(data.gpu?.total_memory_bytes)}`],
            [t.compute, data.gpu?.compute_capability], [t.driver, data.gpu?.driver],
          ]} />
          <div className="dash-stack">
            <Details title={t.runtime} unavailable={t.unavailable} rows={[
              ["OS", data.os], ["CPU architecture", data.cpu.architecture], ["Python", data.python], ["PyTorch", data.torch],
              ["CUDA", data.cuda_available ? data.cuda_version ?? t.available : t.unavailable], ["cuDNN", data.cudnn],
            ]} />
            <Details title={t.checkpoints} unavailable={t.unavailable} rows={data.models.map((model) => [
              modelLabels[model.id] ?? model.id, model.available ? t.available : t.unavailable,
            ])} />
          </div>
        </div>
      )}
    </div>
  );
}
