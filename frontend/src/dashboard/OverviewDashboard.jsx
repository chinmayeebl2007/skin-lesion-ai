import { Activity, ArrowUpRight, Cpu, Layers3, Microscope } from "lucide-react";
import { dashboardText, projectName } from "../i18n/dashboardText";
import { useDashboardState } from "./useDashboardState";

// Recorded in artifacts/reports/resnet18_test_evaluation.json.
const testMetrics = [81.76, 66.24, 63.90, 81.45];

export default function OverviewDashboard() {
  const { language, hardware, health, reports, benchmark } = useDashboardState();
  const t = dashboardText[language];
  const detected = hardware.data;
  const model = detected?.models.find(({ id }) => id === "resnet18");
  const rows = reports.data?.experiments?.inference?.rows.filter((row) => row.batch_size === 1) ?? [];
  const metrics = [
    [Microscope, t.model, "ResNet-18", model ? (model.available ? t.available : t.unavailable) : null],
    [Layers3, t.classes, "7"],
    [Cpu, "CPU", detected?.cpu.model ?? detected?.cpu.architecture],
    [Activity, "GPU", detected?.gpu?.name, detected?.cuda_available ? t.cuda : null],
  ];

  return (
    <div className="dash-stack">
      <section className="dash-intro">
        <div>
          <h2>{projectName}</h2>
          <p className="dash-intro-tagline">{t.tagline}</p>
          <p>{t.summary}</p>
          <div className="dash-actions">
            <a className="dash-button" href="#/classification">{t.classify}<ArrowUpRight size={16} /></a>
            <a className="dash-button dash-secondary" href="#/benchmarks">{t.benchmark}</a>
          </div>
        </div>
        <div className="dash-intro-icon" aria-hidden="true"><Microscope size={70} strokeWidth={1.15} /></div>
      </section>
      <div className="dash-metric-grid">
        {metrics.map(([Icon, label, value, detail]) => (
          <article className="dash-panel dash-metric" key={label}>
            <Icon size={20} aria-hidden="true" /><span>{label}</span><strong>{value ?? (hardware.loading ? t.loading : t.unavailable)}</strong>
            {detail && <small>{detail}</small>}
          </article>
        ))}
      </div>
      {(hardware.error || health.error) && (
        <p className="dash-alert" role="alert">{hardware.error ? t.error : t.offline} <a href="#/system">{t.system}</a></p>
      )}
      {benchmark.active && <p className="dash-alert" role="status">{t.active} · <a href="#/benchmarks">{t.openRun}</a></p>}
      <div className="dash-overview-grid">
        <section className="dash-panel">
          <h2>{t.historical}</h2><p>{t.reportScope}</p>
          {rows.length ? (
            <div className="dash-historical">
              {rows.map((row) => (
                <div key={row.device}>
                  <span>{row.device === "cuda" ? row.device_name : "CPU"}</span>
                  <strong>{row.throughput_images_per_second?.toFixed(2) ?? "—"} <small>{t.throughput}</small></strong>
                  <small>{row.avg_latency_ms_per_image?.toFixed(2) ?? "—"} {t.latency} · {row.images_per_repeat} {t.images} × {row.repeats} {t.repeats}</small>
                </div>
              ))}
            </div>
          ) : <p role={reports.error ? "alert" : "status"}>{reports.error ? t.error : reports.loading ? t.loading : t.noData}</p>}
          <a className="dash-text-link" href="#/benchmarks?report=inference">{t.historicalLink} <ArrowUpRight size={15} /></a>
        </section>
        <section className="dash-panel">
          <h2>{t.modelResults}</h2><p>{t.evaluationScope}</p>
          <dl className="dash-evaluation">
            {testMetrics.map((value, index) => (
              <div key={t.modelMetrics[index]}><dt>{t.modelMetrics[index]}</dt><dd>{value.toFixed(2)}%</dd></div>
            ))}
          </dl>
        </section>
      </div>
    </div>
  );
}
