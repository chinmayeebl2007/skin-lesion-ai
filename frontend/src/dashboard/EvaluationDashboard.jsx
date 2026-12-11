import { useState } from "react";
import { requestJson } from "../api/config";
import { useDashboardState } from "./useDashboardState";
import { Bars, ResourceState, Table } from "./researchShared";
import { fmt, pct, useCopy, useResearch } from "./researchData";

function CsvTable({ rows }) {
  const columns = Object.keys(rows?.[0] ?? {});
  return columns.length ? <Table columns={columns.map((key) => key || "Actual")} rows={rows.map((row) => columns.map((key) => row[key]))} /> : <p>N/A</p>;
}

export default function EvaluationDashboard() {
  const t = useCopy();
  const { hardware } = useDashboardState();
  const report = useResearch("/api/research/evaluation");
  const [selected, setSelected] = useState(2);
  const [files, setFiles] = useState([]);
  const [comparison, setComparison] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const evaluation = report.data?.evaluations[selected];

  async function compare(event) {
    event.preventDefault();
    if (busy || !files.length) return;
    setBusy(true);
    setError("");
    setComparison(null);
    try {
      const body = new FormData();
      for (const file of files) body.append("files", file);
      setComparison(await requestJson("/api/research/consistency", { method: "POST", body }));
    } catch (failure) {
      setError(failure.message);
    } finally { setBusy(false); }
  }

  return <div className="dash-stack">
    <section className="dash-panel">
      <h2>{t("CPU/GPU prediction consistency", "CPU/GPU ಊಹೆಯ ಸ್ಥಿರತೆ")}</h2>
      <p>{t("Select up to four images. The same ResNet-18 checkpoint and preprocessing run in FP32 on both devices. Top-3 compares unordered class sets.", "ನಾಲ್ಕು ಚಿತ್ರಗಳವರೆಗೆ ಆಯ್ಕೆಮಾಡಿ. ಒಂದೇ ResNet-18 ಮತ್ತು FP32 ಪ್ರಕ್ರಿಯೆ ಎರಡೂ ಸಾಧನಗಳಲ್ಲಿ ನಡೆಯುತ್ತದೆ. ಮೊದಲ ಮೂರು ವರ್ಗಗಳನ್ನು ಸಮೂಹವಾಗಿ ಹೋಲಿಸಲಾಗುತ್ತದೆ.")}</p>
      {!hardware.data?.cuda_available && <p>{t("N/A · a usable CUDA device is required.", "N/A · CUDA ಸಾಧನ ಅಗತ್ಯ.")}</p>}
      <form className="research-form" onSubmit={compare}>
        <label>{t("Comparison images", "ಹೋಲಿಕೆಯ ಚಿತ್ರಗಳು")}<input disabled={busy} type="file" accept="image/jpeg,image/png,image/webp" multiple onChange={(event) => setFiles(Array.from(event.target.files))} /></label>
        <button className="dash-button" disabled={busy || !hardware.data?.cuda_available || files.length < 1 || files.length > 4}>{busy ? t("Comparing…", "ಹೋಲಿಸಲಾಗುತ್ತಿದೆ…") : t("Compare predictions", "ಊಹೆಗಳನ್ನು ಹೋಲಿಸಿ")}</button>
      </form>
      {files.length > 4 && <p role="alert">{t("Select no more than four images.", "ನಾಲ್ಕಕ್ಕಿಂತ ಹೆಚ್ಚು ಚಿತ್ರ ಆಯ್ಕೆ ಮಾಡಬೇಡಿ.")}</p>}
      {error && <p role="alert">{error}</p>}
      {comparison && <div>
        <p>Top-1 {comparison.top1_count}/{comparison.count} · Top-3 {comparison.top3_count}/{comparison.count} · {t("Absolute tolerance", "ಸಹಿಷ್ಣುತೆ")} {comparison.absolute_tolerance}</p>
        {comparison.rows.map((row, index) => <details key={index}><summary>{t("Image", "ಚಿತ್ರ")} {index + 1} · CPU {row.cpu_top3.join(", ")} · GPU {row.gpu_top3.join(", ")} · Δ max {fmt(row.max_absolute_difference, 8)} · {row.within_tolerance ? "≤" : ">"} {comparison.absolute_tolerance}{row.near_tie ? t(" · near tie at a ranking boundary", " · ವರ್ಗಗಳ ಅಂಕಗಳು ಬಹಳ ಹತ್ತಿರದಲ್ಲಿವೆ") : ""}</summary>
          <Table columns={[t("Class", "ವರ್ಗ"), "CPU", "GPU", "Absolute Δ"]} rows={row.probabilities.map((p) => [p.class, fmt(p.cpu, 7), fmt(p.gpu, 7), fmt(p.absolute_difference, 8)])} />
        </details>)}
      </div>}
    </section>
    <section className="dash-panel">
      <h2>{t("Saved validation model comparison", "ಉಳಿಸಿದ ಮಾನ್ಯತಾ ಮಾದರಿಗಳ ಹೋಲಿಕೆ")}</h2>
      <ResourceState {...report} />
      <Table columns={[t("Model", "ಮಾದರಿ"), "Accuracy", "Macro precision", "Macro recall", "Macro F1", "Weighted F1"]} rows={(report.data?.validation_comparison ?? []).map((row) => [row.model, ...["accuracy", "macro_precision", "macro_recall_sensitivity", "macro_f1", "weighted_f1"].map((key) => pct(row[key]))])} />
    </section>
    <section className="dash-panel">
      <h2>{t("Class metrics and confusion matrix", "ವರ್ಗದ ಮಾಪನಗಳು ಮತ್ತು ಗೊಂದಲ ಕೋಷ್ಟಕ")}</h2>
      <label>{t("Evaluation split", "ಮೌಲ್ಯಮಾಪನ ವಿಭಜನೆ")} <select value={selected} onChange={(event) => setSelected(+event.target.value)}>{(report.data?.evaluations ?? []).map((item, index) => <option key={index} value={index}>{item.model} · {item.split === "test" ? t("held-out test", "ಪ್ರತ್ಯೇಕ ಪರೀಕ್ಷೆ") : t("validation", "ಮಾನ್ಯತೆ")}</option>)}</select></label>
      {evaluation && <>
        <p>{t("Accuracy", "ನಿಖರತೆ")} {pct(evaluation.metrics.accuracy)} · Macro F1 {pct(evaluation.metrics.macro_f1)}. {t("ROC/AUC N/A: probability files sufficient for this comparison are unavailable.", "ROC/AUC N/A: ಸಾಕಷ್ಟು ಸಂಭವನೀಯತೆ ದತ್ತಾಂಶ ಲಭ್ಯವಿಲ್ಲ.")}</p>
        <CsvTable rows={evaluation.per_class} />
        <h3>{t("Confusion matrix: actual rows, predicted columns", "ಗೊಂದಲ ಕೋಷ್ಟಕ: ನಿಜವಾದ ಸಾಲುಗಳು, ಊಹಿಸಿದ ಕಾಲಮ್‌ಗಳು")}</h3>
        <CsvTable rows={evaluation.confusion_matrix} />
        {Object.keys(evaluation.history).length > 0 && <>
          <h3>{t("Training and validation curves", "ತರಬೇತಿ ಮತ್ತು ಮಾನ್ಯತಾ ಮಾಪನಗಳು")}</h3>
          {Object.keys(evaluation.history).filter((key) => key.startsWith("train_")).map((key) => (
            <details key={key}><summary>{key.replace("train_", "")}</summary><Bars points={evaluation.history[key].flatMap((value, index) => [
              { label: `Train ${index + 1}`, value }, { label: `Validation ${index + 1}`, value: evaluation.history[key.replace("train_", "validation_")]?.[index] },
            ])} /></details>
          ))}
        </>}
      </>}
      {report.data?.evaluations.find((item) => item.split === "test") && <p>{t("Held-out ResNet-18 recall", "ಪ್ರತ್ಯೇಕ ಪರೀಕ್ಷೆಯ ResNet-18 ರಿಕಾಲ್")}: {report.data.evaluations.find((item) => item.split === "test").per_class.filter((row) => ["mel", "df"].includes(row.class)).map((row) => `${row.class} ${pct(row.recall_sensitivity)} (n=${row.support})`).join(" · ")}. {t("Class imbalance and limited minority-class supports constrain interpretation.", "ವರ್ಗ ಅಸಮತೋಲನ ಮತ್ತು ಕೆಲವು ವರ್ಗಗಳ ಕಡಿಮೆ ಉದಾಹರಣೆಗಳು ಅರ್ಥೈಸುವಿಕೆಯನ್ನು ಮಿತಿಗೊಳಿಸುತ್ತವೆ.")}</p>}
    </section>
    <section className="dash-panel">
      <h2>{t("HAM10000 distribution and lesion-level splits", "HAM10000 ವರ್ಗಗಳು ಮತ್ತು ಗಾಯ-ಮಟ್ಟದ ವಿಭಜನೆ")}</h2>
      <CsvTable rows={report.data?.distribution} />
      <CsvTable rows={report.data?.splits} />
    </section>
  </div>;
}

