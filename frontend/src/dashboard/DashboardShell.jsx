import { useEffect, useRef } from "react";
import { ChevronLeft, ChevronRight, Menu, Microscope, X } from "lucide-react";
import { benchmarkText } from "../i18n/benchmarkText";
import { dashboardText, projectName } from "../i18n/dashboardText";
import { routes } from "./routes";
import { useDashboardState } from "./useDashboardState";
import "./DashboardShell.css";

function Navigation({ route, language, onNavigate }) {
  return (
    <nav className="dash-nav" aria-label={dashboardText[language].navigation}>
      {routes.map(({ path, icon: Icon, stage, ...labels }) => (
        <a key={path} href={`#${path}`} aria-current={route.path === path ? "page" : undefined}
          aria-label={labels[language]} title={labels[language]} onClick={onNavigate}>
          <Icon size={18} aria-hidden="true" />
          <span>{labels[language]}</span>
          {stage && <small aria-label={`${dashboardText[language].scheduled} ${stage}`}>{stage}</small>}
        </a>
      ))}
    </nav>
  );
}

export default function DashboardShell({ route, children }) {
  const { language, setLanguage, theme, setTheme, sidebar, setSidebar, health, benchmark } = useDashboardState();
  const t = dashboardText[language];
  const b = benchmarkText[language];
  const drawer = useRef(null);
  const main = useRef(null);
  const collapsed = sidebar === "collapsed";
  const connected = health.data?.model_loaded && !health.error;

  useEffect(() => {
    main.current?.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }, [route.path]);

  return (
    <div className={`dash-shell ${collapsed ? "dash-collapsed" : ""}`}>
      <button className="dash-skip" onClick={() => main.current?.focus()}>{t.skip}</button>
      <aside className="dash-sidebar">
        <div className="dash-logo"><div className="identity-mark"><Microscope size={19} strokeWidth={2.2} aria-hidden="true" /></div><span>{projectName}</span></div>
        <Navigation route={route} language={language} />
        <button className="dash-collapse" aria-label={collapsed ? t.expand : t.collapse}
          title={collapsed ? t.expand : t.collapse} aria-expanded={!collapsed}
          onClick={() => setSidebar(collapsed ? "expanded" : "collapsed")}>
          {collapsed ? <ChevronRight size={18} /> : <ChevronLeft size={18} />}
          <span>{t.collapse}</span>
        </button>
      </aside>
      <dialog ref={drawer} className="dash-drawer" aria-label={t.navigation}>
        <div className="dash-drawer-head">
          <strong>{t.navigation}</strong>
          <button onClick={() => drawer.current?.close()} aria-label={t.close}><X size={20} /></button>
        </div>
        <Navigation route={route} language={language} onNavigate={() => drawer.current?.close()} />
      </dialog>
      <div className="dash-workspace">
        <header className="dash-header">
          <div className="dash-brand">
            <button className="dash-menu" onClick={() => drawer.current?.showModal()} aria-label={t.menu}><Menu size={22} /></button>
            <div className="identity-mark"><Microscope size={19} strokeWidth={2.2} aria-hidden="true" /></div>
            <div><strong>{projectName}</strong><p>{t.tagline}</p></div>
          </div>
          <div className="dash-controls">
            <span className="dash-readiness" role="status" data-ready={Boolean(connected)}>
              <i />{connected ? t.ready : health.loading && !health.error ? t.checking : t.offline}
            </span>
            <select aria-label={t.language} value={language} onChange={(event) => setLanguage(event.target.value)}>
              <option value="en">English</option><option value="kn">ಕನ್ನಡ</option>
            </select>
            <select aria-label={t.theme} value={theme} onChange={(event) => setTheme(event.target.value)}>
              <option value="light">{t.light}</option><option value="dark">{t.dark}</option>
            </select>
          </div>
          {(benchmark.active || benchmark.job?.state === "cancelled") && (
            <div className="dash-job">
              <span role="status">{benchmark.cancelPending ? t.cancelRequest : b[benchmark.job?.state] ?? t.reconnecting}
                {benchmark.active && benchmark.job?.request && ` · ${benchmark.job.request.device.toUpperCase()} · ${benchmark.job.request.sample_count} ${t.images}`}
              </span>
              <a href="#/benchmarks">{t.openRun}</a>
              {benchmark.active && <button onClick={benchmark.cancel}
                disabled={benchmark.cancelPending || benchmark.job?.state === "cancelling"}>{b.cancel}</button>}
              {benchmark.error && <span role="alert">{benchmark.error}</span>}
            </div>
          )}
        </header>
        <main className="dash-content" ref={main} tabIndex={-1}>
          <h1 className="dash-page-title">{route[language]}</h1>
          {children}
        </main>
      </div>
    </div>
  );
}
