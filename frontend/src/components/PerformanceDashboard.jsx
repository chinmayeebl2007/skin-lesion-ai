import { useMemo, useState } from "react";
import {
  Activity,
  Cpu,
  Database,
  Gauge,
  HardDrive,
  RefreshCw,
  Zap,
} from "lucide-react";
import "./PerformanceDashboard.css";

import { useDashboardState } from "../dashboard/useDashboardState";
import { benchmarkText, savedBenchmarkText } from "../i18n/benchmarkText";

const formatNumber = (value, digits = 2) => {
  if (value == null || value === "") return "—";

  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : "—";
};

const formatTime = (seconds) => {
  if (seconds == null || seconds === "") return "?";
  const value = Number(seconds);

  if (!Number.isFinite(value)) return "—";
  if (value < 1) return `${(value * 1000).toFixed(2)} ms`;

  return `${value.toFixed(3)} s`;
};

const getRows = (experiment) => experiment?.rows || [];

function MetricCard({
  label,
  value,
  detail,
  icon: Icon,
  tone = "green",
}) {
  return (
    <article className={`pd-metric-card pd-tone-${tone}`}>
      <div className="pd-metric-top">
        <span>{label}</span>
        <span className="pd-metric-icon">
          <Icon size={17} />
        </span>
      </div>
      <strong>{value}</strong>
      <small>{detail}</small>
    </article>
  );
}

function ThroughputChart({
  text,
  cpuValue,
  gpuValue,
  cpuLabel = "CPU",
  gpuLabel = "GPU",
}) {
  const maxValue = Math.max(
    Number(cpuValue) || 0,
    Number(gpuValue) || 0,
    1
  );

  const cpuWidth = Math.max(
    0,
    ((Number(cpuValue) || 0) / maxValue) * 100
  );

  const gpuWidth = Math.max(
    0,
    ((Number(gpuValue) || 0) / maxValue) * 100
  );

  return (
    <div className="pd-chart">
      <div className="pd-chart-row">
        <div className="pd-chart-label">
          <span className="pd-legend-dot pd-cpu-dot" />
          <span>{cpuLabel}</span>
          <strong>{formatNumber(cpuValue)} img/s</strong>
        </div>
        <div className="pd-track" tabIndex={0} aria-label={`${cpuLabel}: ${cpuValue ?? "?"} img/s`} data-tooltip={`${cpuLabel}: ${cpuValue ?? "?"} img/s`}>
          <div
            className="pd-bar pd-cpu-bar"
            style={{ width: `${cpuWidth}%` }}
          />
        </div>
      </div>

      <div className="pd-chart-row">
        <div className="pd-chart-label">
          <span className="pd-legend-dot pd-gpu-dot" />
          <span>{gpuLabel}</span>
          <strong>{formatNumber(gpuValue)} img/s</strong>
        </div>
        <div className="pd-track" tabIndex={0} aria-label={`${gpuLabel}: ${gpuValue ?? "?"} img/s`} data-tooltip={`${gpuLabel}: ${gpuValue ?? "?"} img/s`}>
          <div
            className="pd-bar pd-gpu-bar"
            style={{ width: `${gpuWidth}%` }}
          />
        </div>
      </div>

      <p className="pd-chart-footnote">{text.chartNote}</p>
    </div>
  );
}

function PerformanceDashboard({ language = "en", initialExperiment = "inference" }) {
  const text = { ...benchmarkText[language], ...savedBenchmarkText[language] };
  const { reports: { data, loading, error, refresh: loadData } } = useDashboardState();
  const [experimentKey, setExperimentKey] = useState(initialExperiment);
  const [batchSize, setBatchSize] = useState("");
  const [sampleCount, setSampleCount] = useState("");
  const [cpuThreads, setCpuThreads] = useState("");

  const experiment = data?.experiments?.[experimentKey];
  const rows = getRows(experiment);

  const batchOptions = useMemo(
    () =>
      [
        ...new Set(
          rows
            .map((row) => Number(row.batch_size))
            .filter(Number.isFinite)
        ),
      ].sort((a, b) => a - b),
    [rows]
  );

  const sampleOptions = useMemo(
    () =>
      [
        ...new Set(
          rows
            .map((row) => Number(row.sample_count))
            .filter(Number.isFinite)
        ),
      ].sort((a, b) => a - b),
    [rows]
  );

  const threadOptions = useMemo(
    () =>
      [
        ...new Set(
          rows
            .filter((row) => row.device === "cpu")
            .map((row) => Number(row.cpu_threads))
            .filter(Number.isFinite)
        ),
      ].sort((a, b) => a - b),
    [rows]
  );

  const selectedBatch = Number(batchSize || batchOptions[0]);
  const selectedSample = Number(
    sampleCount || sampleOptions[sampleOptions.length - 1]
  );

  const preferredThreads = Number(
    data?.experiments?.threads?.original_cpu_threads
  );

  const defaultThreads = threadOptions.includes(preferredThreads)
    ? preferredThreads
    : threadOptions[threadOptions.length - 1];

  const selectedThreads = Number(cpuThreads || defaultThreads);

  const selectedRows = useMemo(() => {
    if (!experiment) return [];

    if (experimentKey === "inference") {
      return rows.filter(
        (row) => Number(row.batch_size) === selectedBatch
      );
    }

    if (experimentKey === "scalability") {
      return rows.filter(
        (row) =>
          Number(row.batch_size) === selectedBatch &&
          Number(row.sample_count) === selectedSample
      );
    }

    return rows.filter(
      (row) => Number(row.batch_size) === selectedBatch
    );
  }, [
    experiment,
    experimentKey,
    rows,
    selectedBatch,
    selectedSample,
  ]);

  const cpuRow =
    experimentKey === "threads"
      ? selectedRows.find(
          (row) =>
            row.device === "cpu" &&
            Number(row.cpu_threads) === selectedThreads
        )
      : selectedRows.find((row) => row.device === "cpu");

  const gpuRow = selectedRows.find(
    (row) => row.device === "cuda"
  );

  const speedup =
    cpuRow && gpuRow && Number(gpuRow.total_time_seconds) > 0
      ? Number(cpuRow.total_time_seconds) /
        Number(gpuRow.total_time_seconds)
      : null;

  const memoryMb =
    experimentKey === "scalability"
      ? gpuRow?.additional_peak_gpu_memory_mb
      : null;

  const peakCpuRam = cpuRow?.peak_cpu_ram_mb;
  const additionalCpuRam = cpuRow?.additional_peak_cpu_ram_mb;
  const baselineCpuRam = cpuRow?.baseline_cpu_ram_mb;

  const model = data?.model;

  return (
    <section className="pd-section" id="performance-analysis">
      <div className="pd-container">
        <div className="pd-heading">
          <div>
            <span className="pd-eyebrow">
              <Activity size={14} />{text.parallel}</span>
            <h2>{text.saved}</h2>
            <p>{text.intro}</p>
          </div>

          <button
            className="pd-refresh"
            type="button"
            onClick={loadData}
            disabled={loading}
          >
            <RefreshCw
              size={15}
              className={loading ? "pd-spin" : ""}
            />
            {text.refresh}
          </button>
        </div>

        {loading && (
          <div className="pd-state">
            Loading benchmark reports…
          </div>
        )}

        {!loading && error && (
          <div className="pd-error">
            <strong>{text.savedError}</strong>
            <span>{error}</span>
            <small>{text.savedHint}</small>
            <button type="button" onClick={loadData}>{text.retry}</button>
          </div>
        )}

        {!loading && !error && data && (
          <>
            <div className="pd-controls">
              <label>
                {text.experiment}
                <select
                  value={experimentKey}
                  onChange={(event) => {
                    setExperimentKey(event.target.value);
                    setBatchSize("");
                    setSampleCount("");
                    setCpuThreads("");
                  }}
                >
                  <option value="inference">{text.inference}</option>
                  <option value="scalability">{text.scale}</option>
                  <option value="threads">{text.threadRun}</option>
                </select>
              </label>

              <label>{text.batch}<select
                  value={batchSize || String(batchOptions[0] ?? "")}
                  onChange={(event) =>
                    setBatchSize(event.target.value)
                  }
                >
                  {batchOptions.map((value) => (
                    <option key={value} value={value}>
                      {value} {text.images}
                    </option>
                  ))}
                </select>
              </label>

              {experimentKey === "scalability" && (
                <label>{text.sampleLabel}<select
                    value={
                      sampleCount ||
                      String(sampleOptions[sampleOptions.length - 1] ?? "")
                    }
                    onChange={(event) =>
                      setSampleCount(event.target.value)
                    }
                  >
                    {sampleOptions.map((value) => (
                      <option key={value} value={value}>
                        {value} {text.images}
                      </option>
                    ))}
                  </select>
                </label>
              )}

              {experimentKey === "threads" && (
                <label>{text.threads}<select
                    value={cpuThreads || String(defaultThreads ?? "")}
                    onChange={(event) =>
                      setCpuThreads(event.target.value)
                    }
                  >
                    {threadOptions.map((value) => (
                      <option key={value} value={value}>
                        {value} {text.threads}
                      </option>
                    ))}
                  </select>
                </label>
              )}
            </div>

            <div className="pd-meta-grid">
              <div className="pd-meta-card">
                <span className="pd-meta-icon">
                  <Database size={17} />
                </span>
                <div>
                  <small>{text.input}</small>
                  <strong>
                    {model?.image_width} × {model?.image_height} px
                  </strong>
                </div>
              </div>

              <div className="pd-meta-card">
                <span className="pd-meta-icon">
                  <Activity size={17} />
                </span>
                <div>
                  <small>{text.batch}</small>
                  <strong>{selectedBatch || "—"} {text.images}</strong>
                </div>
              </div>

              <div className="pd-meta-card">
                <span className="pd-meta-icon">
                  <HardDrive size={17} />
                </span>
                <div>
                  <small>{text.checkpoint}</small>
                  <strong>
                    {model?.checkpoint_size_mb != null
                      ? `${formatNumber(model.checkpoint_size_mb)} MiB`
                      : text.notFound}
                  </strong>
                </div>
              </div>

              <div className="pd-meta-card">
                <span className="pd-meta-icon">
                  <Cpu size={17} />
                </span>
                <div>
                  <small>{text.cpuRam}</small>
                  <strong>
                    {peakCpuRam != null
                      ? `${formatNumber(peakCpuRam)} MiB`
                      : "—"}
                  </strong>
                </div>
              </div>
            </div>

            <div className="pd-summary-grid">
              <MetricCard
                label={text.cpuRate}
                value={
                  cpuRow
                    ? `${formatNumber(cpuRow.throughput_images_per_second)} img/s`
                    : "—"
                }
                detail={
                  experimentKey === "threads"
                    ? `${selectedThreads} ${text.threads}`
                    : text.cpuRecorded
                }
                icon={Cpu}
                tone="blue"
              />

              <MetricCard
                label={text.gpuRate}
                value={
                  gpuRow
                    ? `${formatNumber(gpuRow.throughput_images_per_second)} img/s`
                    : "—"
                }
                detail={gpuRow?.device_name || text.gpuMissing}
                icon={Zap}
              />

              <MetricCard
                label={text.speedup}
                value={
                  speedup != null
                    ? `${formatNumber(speedup)}×`
                    : "—"
                }
                detail="CPU execution time ÷ GPU execution time"
                icon={Gauge}
                tone="purple"
              />

              <MetricCard
                label={text.gpuMemory}
                value={
                  memoryMb != null
                    ? `${formatNumber(memoryMb)} MiB`
                    : "—"
                }
                detail={
                  experimentKey === "scalability"
                    ? text.allocatedDelta
                    : text.scalingOnly
                }
                icon={HardDrive}
                tone="amber"
              />
            </div>

            <div className="pd-content-grid">
              <article className="pd-panel">
                <div className="pd-panel-heading">
                  <div>
                    <span>{text.comparisonTitle}</span>
                    <h3>{text.throughput}</h3>
                  </div>
                  <span className="pd-unit">{text.perSecond}</span>
                </div>

                {cpuRow && gpuRow ? (
                  <ThroughputChart
                    text={text}
                    cpuValue={cpuRow.throughput_images_per_second}
                    gpuValue={gpuRow.throughput_images_per_second}
                  />
                ) : (
                  <div className="pd-empty">{text.noMatch}</div>
                )}
              </article>

              <article className="pd-panel">
                <div className="pd-panel-heading">
                  <div>
                    <span>{text.measured}</span>
                    <h3>{text.execution}</h3>
                  </div>
                </div>

                <div className="pd-detail-list">
                  <div>
                    <span>{text.cpuTime}</span>
                    <strong>
                      {cpuRow
                        ? formatTime(cpuRow.total_time_seconds)
                        : "—"}
                    </strong>
                  </div>

                  <div>
                    <span>{text.gpuTime}</span>
                    <strong>
                      {gpuRow
                        ? formatTime(gpuRow.total_time_seconds)
                        : "—"}
                    </strong>
                  </div>

                  <div>
                    <span>{text.cpuLatency}</span>
                    <strong>
                      {cpuRow
                        ? `${formatNumber(cpuRow.avg_latency_ms_per_image)} ms`
                        : "—"}
                    </strong>
                  </div>

                  <div>
                    <span>{text.gpuLatency}</span>
                    <strong>
                      {gpuRow
                        ? `${formatNumber(gpuRow.avg_latency_ms_per_image)} ms`
                        : "—"}
                    </strong>
                  </div>

                  <div>
                    <span>{text.imagesExperiment}</span>
                    <strong>
                      {experimentKey === "inference"
                        ? cpuRow?.images_per_repeat ?? "—"
                        : cpuRow?.sample_count ?? "—"}
                    </strong>
                  </div>

                  <div>
                    <span>{text.repeats}</span>
                    <strong>{cpuRow?.repeats ?? "—"}</strong>
                  </div>

                  <div>
                    <span>{text.baselineRam}</span>
                    <strong>
                      {baselineCpuRam != null
                        ? `${formatNumber(baselineCpuRam)} MiB`
                        : "—"}
                    </strong>
                  </div>

                  <div>
                    <span>{text.cpuRam}</span>
                    <strong>
                      {peakCpuRam != null
                        ? `${formatNumber(peakCpuRam)} MiB`
                        : "—"}
                    </strong>
                  </div>

                  <div>
                    <span>{text.extraRam}</span>
                    <strong>
                      {additionalCpuRam != null
                        ? `${formatNumber(additionalCpuRam)} MiB`
                        : "—"}
                    </strong>
                  </div>
                </div>
              </article>
            </div>

            <article className="pd-panel pd-formula-panel">
              <div className="pd-panel-heading">
                <div>
                  <span>{text.calculationTitle}</span>
                  <h3>{text.calculation}</h3>
                </div>
              </div>

              {cpuRow && gpuRow && speedup != null ? (
                <div className="pd-formula">
                  <div className="pd-formula-step">
                    <small>{text.cpuTime}</small>
                    <strong>
                      {formatNumber(cpuRow.total_time_seconds, 4)} s
                    </strong>
                  </div>

                  <span className="pd-operator">÷</span>

                  <div className="pd-formula-step">
                    <small>{text.gpuTime}</small>
                    <strong>
                      {formatNumber(gpuRow.total_time_seconds, 4)} s
                    </strong>
                  </div>

                  <span className="pd-operator">=</span>

                  <div className="pd-formula-result">
                    <small>{text.calculated}</small>
                    <strong>{formatNumber(speedup)}×</strong>
                  </div>
                </div>
              ) : (
                <p className="pd-muted">{text.needPair}</p>
              )}

              <p className="pd-formula-note">
                {text.formulaNote}
              </p>
            </article>

            {experimentKey === "scalability" && gpuRow && (
              <article className="pd-panel pd-memory-panel">
                <div className="pd-panel-heading">
                  <div>
                    <span>{text.gpuMemoryTitle}</span>
                    <h3>{text.pytorchMemory}</h3>
                  </div>
                </div>

                <div className="pd-memory-grid">
                  <div>
                    <small>{text.additionalPeak}</small>
                    <strong>
                      {gpuRow.additional_peak_gpu_memory_mb != null
                        ? `${formatNumber(gpuRow.additional_peak_gpu_memory_mb)} MiB`
                        : "—"}
                    </strong>
                  </div>

                  <div>
                    <small>{text.peakAlloc}</small>
                    <strong>
                      {gpuRow.peak_gpu_allocated_mb != null
                        ? `${formatNumber(gpuRow.peak_gpu_allocated_mb)} MiB`
                        : "—"}
                    </strong>
                  </div>

                  <div>
                    <small>{text.peakReserve}</small>
                    <strong>
                      {gpuRow.peak_gpu_reserved_mb != null
                        ? `${formatNumber(gpuRow.peak_gpu_reserved_mb)} MiB`
                        : "—"}
                    </strong>
                  </div>

                  <div>
                    <small>{text.totalBatches}</small>
                    <strong>
                      {gpuRow.total_batches_per_run ?? "—"}
                    </strong>
                  </div>
                </div>

                <p className="pd-formula-note">
                  {text.memoryNote}
                </p>
              </article>
            )}

            <article className="pd-panel pd-table-panel">
              <div className="pd-panel-heading">
                <div>
                  <span>{text.rowsTitle}</span>
                  <h3>{text.rows}</h3>
                </div>
                <span className="pd-unit">{text.csv}</span>
              </div>

              <div className="pd-table-wrap" tabIndex={0} aria-label={text.rows}>
                <table>
                  <thead>
                    <tr>
                      <th>{text.device}</th>
                      {experimentKey === "threads" && (
                        <th>{text.threads}</th>
                      )}
                      <th>{text.tableBatch}</th>
                      {experimentKey === "scalability" && (
                        <th>{text.images}</th>
                      )}
                      <th>{text.tableTime}</th>
                      <th>{text.tableLatency}</th>
                      <th>{text.tableRate}</th>
                      <th>{text.tableRam}</th>
                      <th>{text.tableExtra}</th>
                    </tr>
                  </thead>

                  <tbody>
                    {selectedRows.map((row, index) => (
                      <tr
                        key={`${row.device}-${row.cpu_threads ?? "gpu"}-${index}`}
                      >
                        <td>
                          <span
                            className={`pd-device-pill ${
                              row.device === "cuda"
                                ? "pd-device-gpu"
                                : "pd-device-cpu"
                            }`}
                          >
                            {row.device === "cuda"
                              ? row.device_name
                              : "CPU"}
                          </span>
                        </td>

                        {experimentKey === "threads" && (
                          <td>{row.cpu_threads ?? "—"}</td>
                        )}

                        <td>{row.batch_size}</td>

                        {experimentKey === "scalability" && (
                          <td>{row.sample_count}</td>
                        )}

                        <td>
                          {formatNumber(row.total_time_seconds, 4)}
                        </td>

                        <td>
                          {formatNumber(
                            row.avg_latency_ms_per_image,
                            4
                          )}
                        </td>

                        <td>
                          {formatNumber(
                            row.throughput_images_per_second,
                            2
                          )}
                        </td>

                        <td>
                          {formatNumber(row.peak_cpu_ram_mb)}
                        </td>

                        <td>
                          {formatNumber(
                            row.additional_peak_cpu_ram_mb
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </article>

            <div className="pd-scope-note">
              <InfoIcon />
              <div>
                <strong>{text.scopeTitle}</strong>
                <p>
                  {experiment?.measurement_scope ||
                    text.reportSource}{" "}{text.rssNote}
                </p>
              </div>
            </div>
          </>
        )}
      </div>
    </section>
  );
}

function InfoIcon() {
  return <span className="pd-info-mark">i</span>;
}

export default PerformanceDashboard;
