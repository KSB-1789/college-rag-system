"use client";

import { useState, useEffect } from "react";
import Chat from "@/components/Chat";
import DocumentManager from "@/components/DocumentManager";
import { health } from "@/lib/api";

export default function Home() {
  const [backendOk, setBackendOk] = useState<boolean | null>(null);

  useEffect(() => {
    health()
      .then(() => setBackendOk(true))
      .catch(() => setBackendOk(false));
  }, []);

  return (
    <div className="min-h-screen flex flex-col">
      <header className="border-b border-zinc-800 px-4 py-3 text-center">
        <h1 className="text-xl font-semibold text-white">
          RAG System
        </h1>
        <p className="text-sm text-zinc-500">
          Upload documents, ask questions, get cited answers
        </p>
        {backendOk === false && (
          <p className="text-amber-400 text-sm mt-2" role="alert">
            Backend not reachable. Start FastAPI: uvicorn main:app --reload
            --port 8000
          </p>
        )}
      </header>
      <main className="flex-1 flex flex-col md:flex-row gap-4 p-4 max-w-6xl w-full mx-auto">
        <aside className="w-full md:w-72 shrink-0">
          <DocumentManager />
        </aside>
        <section className="flex-1 min-h-[60vh] flex flex-col rounded-xl bg-zinc-900/50 border border-zinc-700 p-4">
          <Chat />
        </section>
      </main>
    </div>
  );
}
