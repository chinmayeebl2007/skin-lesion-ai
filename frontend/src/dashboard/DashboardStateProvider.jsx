import { useCallback, useEffect, useRef, useState } from "react";
import { requestJson } from "../api/config";
import { DashboardState } from "./useDashboardState";
import { useBenchmarkJob } from "./useBenchmarkJob";
import { useClassification } from "./useClassification";

function usePreference(key, fallback, options) {
  const [value, setValue] = useState(() => {
    try {
      const stored = localStorage.getItem(key);
      return options.includes(stored) ? stored : fallback;
    } catch { return fallback; }
  });
  useEffect(() => {
    try { localStorage.setItem(key, value); }
    catch { /* Preferences still work in memory. */ }
  }, [key, value]);
  return [value, setValue];
}

function useSnapshot(path, interval) {
  const [snapshot, setSnapshot] = useState({ data: null, error: "", loading: true });
  const request = useRef(null);

  const refresh = useCallback(async () => {
    if (request.current) return;
    const controller = new AbortController();
    request.current = controller;
    setSnapshot((old) => ({ ...old, loading: true }));
    try {
      const data = await requestJson(path, { signal: controller.signal });
      if (!controller.signal.aborted) setSnapshot({ data, error: "", loading: false });
    } catch (failure) {
      if (!controller.signal.aborted) setSnapshot((old) => ({ ...old, error: failure.message, loading: false }));
    } finally {
      if (request.current === controller) request.current = null;
    }
  }, [path]);

  useEffect(() => {
    const first = setTimeout(refresh, 0);
    const periodic = interval ? setInterval(refresh, interval) : null;
    return () => {
      clearTimeout(first);
      clearInterval(periodic);
      request.current?.abort();
      request.current = null;
    };
  }, [refresh, interval]);

  return { ...snapshot, refresh };
}

export default function DashboardStateProvider({ children }) {
  const [language, setLanguage] = usePreference("skin.language", "en", ["en", "kn"]);
  const [theme, setTheme] = usePreference("skin.theme", "light", ["light", "dark"]);
  const [sidebar, setSidebar] = usePreference("skin.sidebar", "expanded", ["expanded", "collapsed"]);
  const health = useSnapshot("/api/health", 15000);
  const hardware = useSnapshot("/api/hardware");
  const reports = useSnapshot("/api/performance");
  const benchmark = useBenchmarkJob();
  const classification = useClassification(health.refresh);

  useEffect(() => {
    document.documentElement.lang = language;
    document.documentElement.dataset.theme = theme;
  }, [language, theme]);

  return (
    <DashboardState.Provider value={{
      language, setLanguage, theme, setTheme, sidebar, setSidebar,
      health, hardware, reports, benchmark, classification,
    }}>
      {children}
    </DashboardState.Provider>
  );
}
