import { useEffect, useRef, useState } from "react";
import { API_BASE_URL, requestJson } from "../api/config";

const base = "/api/performance";
const storageKey = `skin.activeBenchmark:${API_BASE_URL}`;
const initial = { device: "cpu", model: "resnet18", sample_count: 32, batch_size: 8,
  cpu_threads: 1, warmups: 2, repeats: 3 };
const isActive = (job) => ["running", "cancelling"].includes(job?.state);

function readJobId() {
  try { return sessionStorage.getItem(storageKey); }
  catch { return null; }
}

function saveJobId(id) {
  try {
    if (id) sessionStorage.setItem(storageKey, id);
    else sessionStorage.removeItem(storageKey);
  } catch { /* The current session can still track the job in memory. */ }
}

export function useBenchmarkJob() {
  const [id, setId] = useState(readJobId);
  const [job, setJob] = useState(null);
  const [config, setConfig] = useState(initial);
  const [submitting, setSubmitting] = useState(false);
  const [cancelPending, setCancelPending] = useState(false);
  const [error, setError] = useState("");
  const operation = useRef(null);
  const revision = useRef(0);

  useEffect(() => {
    if (!id) return;
    const controller = new AbortController();
    let timer;
    async function poll() {
      const version = revision.current;
      try {
        const next = await requestJson(`${base}/jobs/${id}`, { signal: controller.signal });
        if (controller.signal.aborted) return;
        if (revision.current === version) {
          setJob(next);
          setError("");
          if (!isActive(next)) {
            saveJobId(null);
            setId(null);
            return;
          }
        }
        timer = setTimeout(poll, 700);
      } catch (failure) {
        if (controller.signal.aborted) return;
        if (revision.current === version) {
          setError(failure.message);
          if (failure.status === 404) {
            saveJobId(null);
            setId(null);
            setJob(null);
            return;
          }
        }
        timer = setTimeout(poll, 1500);
      }
    }
    timer = setTimeout(poll, 0);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [id]);

  async function run(settings) {
    if (id || operation.current) return;
    operation.current = "run";
    setSubmitting(true);
    setError("");
    try {
      const next = await requestJson(`${base}/live-benchmark`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(settings),
      });
      saveJobId(next.id);
      setJob(next);
      setId(next.id);
    } catch (failure) {
      setError(failure.message);
    } finally {
      operation.current = null;
      setSubmitting(false);
    }
  }

  async function cancel() {
    if (!id || operation.current || job?.state === "cancelling") return;
    operation.current = "cancel";
    setCancelPending(true);
    setError("");
    revision.current += 1;
    try {
      const next = await requestJson(`${base}/jobs/${id}/cancel`, { method: "POST" });
      revision.current += 1;
      setJob(next);
      if (!isActive(next)) {
        saveJobId(null);
        setId(null);
      }
    } catch (failure) {
      setError(failure.message);
    } finally {
      operation.current = null;
      setCancelPending(false);
    }
  }

  return { config, setConfig, job, active: Boolean(id), submitting, cancelPending, error, run, cancel };
}
