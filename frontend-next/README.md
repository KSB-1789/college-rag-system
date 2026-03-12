# College RAG – Next.js Frontend (Phase 4)

- **Next.js 14** (App Router), TypeScript, Tailwind CSS
- **Chat UI**: mode (normal / exam / eli12), conversation history, source citations
- **Document management**: upload (PDF, DOCX, TXT, MD), list sources, delete, clear all
- **Real-time**: stats refresh every 10s; backend health check on load

## Setup

```bash
cd frontend-next
npm install
cp .env.local.example .env.local   # optional; default API is http://localhost:8000
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). Ensure the FastAPI backend is running on port 8000.

## Build

```bash
npm run build
npm start
```

## Environment

| Variable | Description |
|----------|-------------|
| `NEXT_PUBLIC_API_URL` | FastAPI base URL (default: `http://localhost:8000`) |
