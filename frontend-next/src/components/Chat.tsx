"use client";

import { useState, useRef, useEffect } from "react";
import { query as apiQuery, deleteConversation, type QueryResponse } from "@/lib/api";

type Message = { role: "user" | "assistant"; content: string; sources?: QueryResponse["sources"] };

export default function Chat() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [mode, setMode] = useState<"normal" | "concise">("normal");
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const q = input.trim();
    if (!q || loading) return;
    setInput("");
    setMessages((prev) => [...prev, { role: "user", content: q }]);
    setLoading(true);
    try {
      const result = await apiQuery(q, mode, conversationId);
      setConversationId(result.conversation_id);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: result.answer,
          sources: result.sources,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `Error: ${err instanceof Error ? err.message : String(err)}`,
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  async function handleClear() {
    if (conversationId) {
      try {
        await deleteConversation(conversationId);
      } catch {
        // best-effort: still clear local chat even if backend delete fails
      }
    }
    setMessages([]);
    setConversationId(null);
  }

  return (
    <div className="flex flex-col h-full max-w-3xl mx-auto">
      <div className="flex gap-2 mb-3">
        {(["normal", "concise"] as const).map((m) => (
          <button
            key={m}
            onClick={() => setMode(m)}
            className={`px-3 py-1.5 rounded-lg text-sm capitalize ${
              mode === m
                ? "bg-violet-600 text-white"
                : "bg-zinc-800 text-zinc-400 hover:bg-zinc-700"
            }`}
          >
            {m}
          </button>
        ))}
        <button
          onClick={handleClear}
          disabled={loading || messages.length === 0}
          className="ml-auto px-3 py-1.5 rounded-lg text-sm bg-zinc-800 text-zinc-400 hover:bg-red-600/20 hover:text-red-400 disabled:opacity-40 disabled:cursor-not-allowed"
        >
          Clear chat
        </button>
      </div>
      <div className="flex-1 overflow-y-auto space-y-4 pb-4">
        {messages.length === 0 && (
          <p className="text-zinc-500 text-center py-8">
            Ask a question about your uploaded documents. Answers are grounded in your data only.
          </p>
        )}
        {messages.map((msg, i) => (
          <div
            key={i}
            className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}
          >
            <div
              className={`max-w-[85%] rounded-2xl px-4 py-3 ${
                msg.role === "user"
                  ? "bg-violet-600 text-white"
                  : "bg-zinc-800 text-zinc-100 border border-zinc-700"
              }`}
            >
              <p className="whitespace-pre-wrap">{msg.content}</p>
              {msg.sources && msg.sources.length > 0 && (
                <div className="mt-3 pt-3 border-t border-zinc-600 text-xs text-zinc-400">
                  Sources:{" "}
                  {msg.sources
                    .map((s) => `${s.file}${s.page ? ` p.${s.page}` : ""}`)
                    .join(", ")}
                </div>
              )}
            </div>
          </div>
        ))}
        {loading && (
          <div className="flex justify-start">
            <div className="bg-zinc-800 rounded-2xl px-4 py-3 border border-zinc-700">
              <span className="animate-pulse">Thinking…</span>
            </div>
          </div>
        )}
        <div ref={bottomRef} />
      </div>
      <form onSubmit={handleSubmit} className="flex gap-2 pt-2">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask a question..."
          className="flex-1 rounded-xl bg-zinc-800 border border-zinc-600 px-4 py-3 text-white placeholder-zinc-500 focus:outline-none focus:ring-2 focus:ring-violet-500"
          disabled={loading}
        />
        <button
          type="submit"
          disabled={loading || !input.trim()}
          className="rounded-xl bg-violet-600 px-5 py-3 font-medium text-white hover:bg-violet-500 disabled:opacity-50 disabled:cursor-not-allowed"
        >
          Send
        </button>
      </form>
    </div>
  );
}
