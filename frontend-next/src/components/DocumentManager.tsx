"use client";

import { useState, useEffect } from "react";
import {
  getStats,
  uploadFiles,
  deleteDocument,
  clearAll,
  type StatsResponse,
} from "@/lib/api";

export default function DocumentManager() {
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadStats() {
    setLoading(true);
    setError(null);
    try {
      const s = await getStats();
      setStats(s);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadStats();
    const t = setInterval(loadStats, 10000);
    return () => clearInterval(t);
  }, []);

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const files = e.target.files;
    if (!files?.length) return;
    setUploading(true);
    setError(null);
    try {
      await uploadFiles(Array.from(files));
      await loadStats();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  }

  async function handleDelete(filename: string) {
    if (!confirm(`Delete "${filename}" from the knowledge base?`)) return;
    setError(null);
    try {
      await deleteDocument(filename);
      await loadStats();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function handleClear() {
    if (!confirm("Clear all documents and conversations?")) return;
    setError(null);
    try {
      await clearAll();
      await loadStats();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <div className="rounded-xl bg-zinc-800/80 border border-zinc-700 p-4">
      <h3 className="font-semibold text-zinc-200 mb-3">Documents</h3>
      {error && (
        <p className="text-red-400 text-sm mb-2" role="alert">
          {error}
        </p>
      )}
      {loading && !stats ? (
        <p className="text-zinc-500 text-sm">Loading…</p>
      ) : stats ? (
        <>
          <p className="text-zinc-400 text-sm mb-3">
            {stats.total_chunks} chunks from {stats.unique_documents} file
            {stats.unique_documents !== 1 ? "s" : ""}. Model: {stats.model_name}
          </p>
          {stats.source_files.length > 0 && (
            <ul className="space-y-1.5 mb-3 max-h-40 overflow-y-auto">
              {stats.source_files.map((f) => (
                <li
                  key={f}
                  className="flex items-center justify-between text-sm text-zinc-300"
                >
                  <span className="truncate">{f}</span>
                  <button
                    type="button"
                    onClick={() => handleDelete(f)}
                    className="text-red-400 hover:text-red-300 ml-2 shrink-0"
                  >
                    Remove
                  </button>
                </li>
              ))}
            </ul>
          )}
        </>
      ) : null}
      <div className="flex flex-wrap gap-2">
        <label className="cursor-pointer rounded-lg bg-violet-600 px-3 py-2 text-sm font-medium text-white hover:bg-violet-500">
          {uploading ? "Uploading…" : "Upload PDF/DOCX/TXT"}
          <input
            type="file"
            accept=".pdf,.docx,.txt,.md"
            multiple
            className="hidden"
            onChange={handleUpload}
            disabled={uploading}
          />
        </label>
        {stats && stats.source_files.length > 0 && (
          <button
            type="button"
            onClick={handleClear}
            className="rounded-lg bg-zinc-700 px-3 py-2 text-sm text-zinc-300 hover:bg-zinc-600"
          >
            Clear all
          </button>
        )}
      </div>
    </div>
  );
}
