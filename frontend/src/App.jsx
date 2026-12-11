import { useEffect, useState } from "react";
import DashboardStateProvider from "./dashboard/DashboardStateProvider";
import DashboardShell from "./dashboard/DashboardShell";
import OverviewDashboard from "./dashboard/OverviewDashboard";
import ClassificationDashboard from "./dashboard/ClassificationDashboard";
import BenchmarkDashboard from "./dashboard/BenchmarkDashboard";
import SystemInformationDashboard from "./dashboard/SystemInformationDashboard";
import PlannedDashboard from "./dashboard/PlannedDashboard";
import HpcDashboard from "./dashboard/HpcDashboard";
import { EnergyDashboard, HardwareMonitoringDashboard } from "./dashboard/MonitoringDashboards";
import EvaluationDashboard from "./dashboard/EvaluationDashboard";
import { BenchmarkHistoryDashboard, ResearchReportsDashboard } from "./dashboard/ReportDashboards";
import { readRoute } from "./dashboard/routes";

export default function App() {
  const [{ route, experiment }, setLocation] = useState(readRoute);
  useEffect(() => {
    const navigate = () => setLocation(readRoute());
    window.addEventListener("hashchange", navigate);
    return () => window.removeEventListener("hashchange", navigate);
  }, []);

  const content = {
    "/": <OverviewDashboard />,
    "/classification": <ClassificationDashboard />,
    "/benchmarks": <BenchmarkDashboard experiment={experiment} />,
    "/hpc-scalability": <HpcDashboard />,
    "/hardware-monitoring": <HardwareMonitoringDashboard />,
    "/energy": <EnergyDashboard />,
    "/model-evaluation": <EvaluationDashboard />,
    "/benchmark-history": <BenchmarkHistoryDashboard />,
    "/research-reports": <ResearchReportsDashboard />,
    "/system": <SystemInformationDashboard />,
  }[route.path] ?? <PlannedDashboard route={route} />;

  return (
    <DashboardStateProvider>
      <DashboardShell route={route}>{content}</DashboardShell>
    </DashboardStateProvider>
  );
}
