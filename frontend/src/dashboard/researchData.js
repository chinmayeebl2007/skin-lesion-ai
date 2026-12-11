import { useEffect, useState } from "react";
import { requestJson } from "../api/config";
import { useDashboardState } from "./useDashboardState";

export function useCopy() {
  const { language } = useDashboardState();
  return (en, kn) => language === "kn" ? kn : en;
}

export function useResearch(path, interval = 0, retain = 0) {
  const [state, setState] = useState({ data: null, error: "", samples: [] });
  useEffect(() => {
    const controller = new AbortController();
    let timer;
    async function load() {
      try {
        const data = await requestJson(path, { signal: controller.signal, cache: "no-store" });
        if (!controller.signal.aborted) {
          setState((old) => ({ data, error: "", samples: retain ? [...old.samples, data].slice(-retain) : [] }));
        }
      } catch (error) {
        if (!controller.signal.aborted) setState((old) => ({ ...old, error: error.message }));
      } finally {
        if (interval && !controller.signal.aborted) timer = setTimeout(load, interval);
      }
    }
    load();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [path, interval, retain]);
  return state;
}

export const fmt = (value, digits = 2) => Number.isFinite(value) ? value.toFixed(digits) : "N/A";
export const pct = (value) => Number.isFinite(value) ? `${fmt(value * 100)}%` : "N/A";
export const modelNames = { baseline: "Baseline CNN", weighted: "Class-weighted CNN", resnet18: "ResNet-18" };

const workload = ["model", "sample_count", "batch_size", "cpu_threads", "warmups", "repeats", "sample_energy"];
const provenance = ["checkpoint_sha256", "sample_ids", "preprocessing", "precision", "scope", "tf32_matmul", "tf32_cudnn", "cudnn_benchmark"];

function environment({ hardware: hw }) {
  if (!hw) return null;
  return [hw.os, hw.python, hw.torch, hw.cuda_version, hw.cudnn, hw.cpu?.model, hw.cpu?.architecture,
    hw.cpu?.physical_cores, hw.cpu?.logical_cores, hw.ram?.total_bytes, hw.gpu?.name, hw.gpu?.driver,
    hw.gpu?.compute_capability, hw.gpu?.total_memory_bytes];
}

export function comparable(a, b, varying) {
  const x = a?.result, y = b?.result;
  if (!x || !y || !x.total_time_seconds || !y.total_time_seconds) return false;
  if ([x, y].some((row) => row.prediction_overlap || row.background_load_flag)) return false;
  const hardware = environment(x);
  return hardware !== null && JSON.stringify(hardware) === JSON.stringify(environment(y)) &&
    workload.filter((key) => key !== varying).every((key) => (a.request[key] ?? false) === (b.request[key] ?? false)) &&
    (varying === "device" ? a.request.device !== b.request.device : a.request.device === b.request.device) &&
    provenance.every((key) => x[key] != null && JSON.stringify(x[key]) === JSON.stringify(y[key]));
}

