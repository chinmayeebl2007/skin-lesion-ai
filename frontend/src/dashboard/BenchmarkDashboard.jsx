import LiveBenchmark from "../components/LiveBenchmark";
import PerformanceDashboard from "../components/PerformanceDashboard";
import { useDashboardState } from "./useDashboardState";

export default function BenchmarkDashboard({ experiment }) {
  const { language } = useDashboardState();
  const report = ["scalability", "threads"].includes(experiment) ? experiment : "inference";
  const saved = <PerformanceDashboard key={report} language={language} initialExperiment={report} />;
  const live = <LiveBenchmark language={language} />;
  return experiment ? <>{saved}{live}</> : <>{live}{saved}</>;
}
