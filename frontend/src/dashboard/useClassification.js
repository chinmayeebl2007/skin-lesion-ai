import { useEffect, useRef, useState } from "react";
import { requestJson } from "../api/config";

const fileTypes = new Set(["image/jpeg", "image/jpg", "image/png", "image/webp"]);

export function useClassification(refreshHealth) {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const pending = useRef(null);

  useEffect(() => () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  function clear() {
    pending.current?.abort();
    pending.current = null;
    setFile(null);
    setPreviewUrl("");
    setResult(null);
    setError("");
    setBusy(false);
  }

  function select(next, copy) {
    if (!fileTypes.has(next.type)) {
      setError(copy.validationType);
      return;
    }
    if (next.size > 10 * 1024 ** 2) {
      setError(copy.validationSize);
      return;
    }
    clear();
    setFile(next);
    setPreviewUrl(URL.createObjectURL(next));
  }

  async function predict(copy) {
    if (!file || pending.current) return;
    const controller = new AbortController();
    pending.current = controller;
    setBusy(true);
    setError("");
    const body = new FormData();
    body.append("file", file);
    try {
      const next = await requestJson("/api/predict", {
        method: "POST", body, signal: controller.signal,
      });
      if (pending.current === controller) setResult(next);
    } catch (failure) {
      if (pending.current === controller) setError(failure.message || copy.predictionFailed);
    } finally {
      if (pending.current === controller) {
        pending.current = null;
        setBusy(false);
        refreshHealth();
      }
    }
  }

  return { file, previewUrl, result, error, busy, clear, select, predict };
}
