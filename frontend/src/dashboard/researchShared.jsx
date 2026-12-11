import { fmt, useCopy } from "./researchData";

export function ResourceState({ data, error }) {
  const t = useCopy();
  if (error) return <p className="dash-alert" role="alert">{error}</p>;
  if (!data) return <p role="status">{t("Loading…", "ಲೋಡ್ ಆಗುತ್ತಿದೆ…")}</p>;
  return null;
}

export function Table({ columns, rows, label }) {
  const t = useCopy();
  return (
    <div className="research-table" tabIndex={0} role="region" aria-label={label ?? t("Data table", "ದತ್ತಾಂಶ ಕೋಷ್ಟಕ")}>
      <table><thead><tr>{columns.map((name, index) => <th scope="col" key={index}>{name}</th>)}</tr></thead>
        <tbody>{rows.length ? rows.map((row, rowIndex) => (
          <tr key={rowIndex}>{row.map((cell, index) => <td key={index}>{cell ?? "N/A"}</td>)}</tr>
        )) : <tr><td colSpan={columns.length}>{t("No records available.", "ದಾಖಲೆಗಳು ಲಭ್ಯವಿಲ್ಲ.")}</td></tr>}</tbody>
      </table>
    </div>
  );
}

export function Bars({ points, max, unit = "" }) {
  const top = max ?? Math.max(1, ...points.map(({ value }) => value || 0));
  return <div className="research-bars">{points.map(({ label, value }, index) => (
    <div key={index}><span>{label}</span>{Number.isFinite(value) ?
      <meter min={0} max={top} value={Math.max(0, value)} aria-label={label} title={`${fmt(value)} ${unit}`} /> :
      <span aria-hidden="true">—</span>}<strong>{fmt(value)} {Number.isFinite(value) ? unit : ""}</strong></div>
  ))}</div>;
}

