import { useDashboardState } from "../dashboard/useDashboardState";
import { benchmarkText } from "../i18n/benchmarkText";
import "./LiveBenchmark.css";

function number(value, digits = 2) {
  return value == null ? "N/A" : Number(value).toFixed(digits);
}

function RunMetrics({ result, text }) {
  return (
    <dl className="lb-stage-metrics">
      <dt>{text.device}</dt><dd>{result.device_name}</dd>
      <dt>{text.batch}</dt><dd>{result.batch_size}</dd>
      <dt>{text.threads}</dt><dd>{result.cpu_threads}</dd>
      <dt>{text.elapsed}</dt><dd>{number(result.total_time_seconds, 4)}</dd>
      <dt>{text.latency}</dt><dd>{number(result.avg_latency_ms_per_image)}</dd>
      <dt>{text.throughput}</dt><dd>{number(result.throughput_images_per_second)} img/s</dd>
      <dt>{text.ram}</dt><dd>{number(result.peak_cpu_ram_mb)}</dd>
      <dt>{text.vram}</dt><dd>{number(result.peak_gpu_memory_mb)}</dd>
    </dl>
  );
}

export default function LiveBenchmark({ language = "en" }) {
  const t = benchmarkText[language];
  const { hardware: snapshot, benchmark } = useDashboardState();
  const hardware = snapshot.data;
  const { config, setConfig, job, active, submitting, error, run } = benchmark;

  function adjust(event) {
    const { name, value, type } = event.target;
    setConfig((previous) => ({
      ...previous, [name]: type === "number" || name === "batch_size" || name === "cpu_threads"
        ? Number(value) : value,
    }));
  }

  const opposite = job?.request.device === "cuda" ? "cpu" : "cuda";
  const busy = active || submitting;

  return (
    <section className="lb-section" id="live-benchmark">
      <div className="lb-container">
        <div className="lb-heading"><h2>{t.title}</h2><p>{t.scope}</p></div>
        {snapshot.error && <p role="alert">{t.hardwareError} {snapshot.error}</p>}
        {!hardware && !snapshot.error && <p role="status">{t.loading}</p>}
        <form onSubmit={(event) => { event.preventDefault(); run(config); }}>
          <fieldset className="lb-stage-controls" disabled={busy || !hardware}>
            <label>{t.device}<select name="device" value={config.device} onChange={adjust}>
              <option value="cpu">CPU</option>
              <option value="cuda" disabled={!hardware?.cuda_available}>GPU{!hardware?.cuda_available && ` — ${t.unavailable}`}</option>
            </select></label>
            <label>{t.model}<select name="model" value={config.model} onChange={adjust}>
              {(hardware?.models ?? []).map((model) => (
                <option key={model.id} value={model.id} disabled={!model.available}>
                  {{ resnet18: "ResNet-18", baseline: "Baseline CNN", weighted: "Class-weighted CNN" }[model.id]}
                </option>
              ))}
            </select></label>
            <label>{t.threads}<select name="cpu_threads" value={config.cpu_threads} onChange={adjust}>
              {(hardware?.cpu.thread_options ?? [1]).map((value) => <option key={value}>{value}</option>)}
            </select></label>
            <label>{t.batch}<select name="batch_size" value={config.batch_size} onChange={adjust}>
              {(hardware?.gpu?.batch_sizes ?? [1, 2, 4, 8, 16, 32]).map((size) => <option key={size}>{size}</option>)}
            </select></label>
            {[["sample_count", t.samples, 1, 256], ["warmups", t.warmups, 0, 10], ["repeats", t.repeats, 1, 30]].map(
              ([name, label, min, max]) => (
                <label key={name}>{label}<input required name={name} type="number" min={min} max={max}
                  value={config[name]} onChange={adjust} /></label>
              ),
            )}
            <button className="lb-stage-button" disabled={!hardware?.models.some((model) => model.id === config.model && model.available)}>{t.run}</button>
          </fieldset>
        </form>
        <div aria-live="polite">
          {active && <p>{t[job.state]}</p>}
          {job?.state === "cancelled" && <p>{t.cancelled}</p>}
          {job?.state === "interrupted" && <p>{t.interrupted}</p>}
          {(error || job?.error) && <p role="alert">{error || job.error}</p>}
        </div>
        {job?.result && (
          <div className="lb-panel">
            <h3>{t.complete}</h3>
            <RunMetrics result={job.result} text={t} />
            {job.result.prediction_overlap && <p>{t.overlap}</p>}
            {job.result.background_load_flag && <p>{t.load}</p>}
            {job.reference ? (
              <>
                <h3>{t.comparison}</h3>
                <RunMetrics result={job.reference} text={t} />
                <p>{t.speedup} {number(job.gpu_speedup)}×</p>
              </>
            ) : (
              <>
                <p>{t.noReference}</p>
                {(opposite === "cpu" || hardware?.cuda_available) && (
                  <button className="lb-stage-button" type="button" disabled={busy}
                    onClick={() => run({ ...job.request, device: opposite })}>{t.generate}</button>
                )}
              </>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
