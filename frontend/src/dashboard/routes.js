import { Activity, BarChart3, Cpu, FileText, Gauge, History, LayoutDashboard, Microscope, Server, Zap } from "lucide-react";

export const routes = [
  { path: "/", en: "Overview", kn: "ಅವಲೋಕನ", icon: LayoutDashboard },
  { path: "/classification", en: "Skin Lesion Classification", kn: "ಚರ್ಮದ ಗಾಯಗಳ ವರ್ಗೀಕರಣ", icon: Microscope },
  { path: "/benchmarks", en: "CPU vs GPU Benchmark", kn: "CPU ಮತ್ತು GPU ಕಾರ್ಯಕ್ಷಮತೆ", icon: Gauge },
  { path: "/hpc-scalability", en: "HPC Scalability", kn: "HPC ವಿಸ್ತರಣಾ ಸಾಮರ್ಥ್ಯ", icon: BarChart3 },
  { path: "/hardware-monitoring", en: "Real-Time Hardware Monitoring", kn: "ನೈಜ-ಸಮಯದ ಯಂತ್ರಾಂಶ ಮೇಲ್ವಿಚಾರಣೆ", icon: Activity },
  { path: "/model-evaluation", en: "Model Evaluation and Prediction Consistency", kn: "ಮಾದರಿ ಮೌಲ್ಯಮಾಪನ ಮತ್ತು ಊಹೆಯ ಸ್ಥಿರತೆ", icon: Cpu },
  { path: "/energy", en: "Energy Analysis and Device Recommendation", kn: "ಶಕ್ತಿ ವಿಶ್ಲೇಷಣೆ ಮತ್ತು ಸಾಧನ ಶಿಫಾರಸು", icon: Zap },
  { path: "/benchmark-history", en: "Benchmark History", kn: "ಕಾರ್ಯಕ್ಷಮತೆ ಪರೀಕ್ಷೆಗಳ ಇತಿಹಾಸ", icon: History },
  { path: "/research-reports", en: "Research Reports and Export", kn: "ಸಂಶೋಧನಾ ವರದಿಗಳು ಮತ್ತು ರಫ್ತು", icon: FileText },
  { path: "/system", en: "System Information", kn: "ವ್ಯವಸ್ಥೆಯ ಮಾಹಿತಿ", icon: Server },
];

export function readRoute() {
  const [path, query] = (location.hash.slice(1) || "/").split("?");
  return { route: routes.find((item) => item.path === path) ?? routes[0], experiment: new URLSearchParams(query).get("report") };
}
