const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export type QueryResponse = {
  answer: string;
  sources: { index: number; file: string; page: number; text: string; score: number }[];
  query: string;
  mode: string;
  conversation_id: string;
  followup_questions?: string[];
};

export type StatsResponse = {
  total_chunks: number;
  unique_documents: number;
  source_files: string[];
  model_name: string;
  embedding_model: string;
};

export type DocumentInfo = {
  filename: string;
  status: string;
  chunks: number;
  error?: string;
};

export async function query(
  q: string,
  mode: string = "normal",
  conversationId?: string | null,
  topK: number = 5
): Promise<QueryResponse> {
  const res = await fetch(`${API_BASE}/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query: q,
      mode,
      conversation_id: conversationId ?? null,
      top_k: topK,
    }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function getStats(): Promise<StatsResponse> {
  const res = await fetch(`${API_BASE}/stats`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function uploadFiles(files: File[]): Promise<DocumentInfo[]> {
  const form = new FormData();
  files.forEach((f) => form.append("files", f));
  const res = await fetch(`${API_BASE}/upload`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function deleteConversation(conversationId: string): Promise<void> {
  const res = await fetch(
    `${API_BASE}/conversation/${encodeURIComponent(conversationId)}`,
    { method: "DELETE" }
  );
  if (!res.ok) throw new Error(await res.text());
}

export async function deleteDocument(filename: string): Promise<void> {
  const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(filename)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await res.text());
}

export async function clearAll(): Promise<void> {
  const res = await fetch(`${API_BASE}/clear`, { method: "POST" });
  if (!res.ok) throw new Error(await res.text());
}

export async function health(): Promise<{ status: string; stats?: unknown }> {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}
