import { dashboardText } from "../i18n/dashboardText";
import { useDashboardState } from "./useDashboardState";

export default function PlannedDashboard({ route }) {
  const { language } = useDashboardState();
  const t = dashboardText[language];
  const Icon = route.icon;
  return (
    <section className="dash-panel dash-planned">
      <Icon size={30} aria-hidden="true" />
      <h2>{t.scheduled} {route.stage}</h2>
      <p>{language === "kn" ? route.knDetail : route.enDetail}</p>
      {route.report && <a className="dash-button" href={`#/benchmarks?report=${route.report}`}>{t.historicalLink}</a>}
      {route.path === "/hardware-monitoring" && <a className="dash-button" href="#/system">{t.system}</a>}
    </section>
  );
}
