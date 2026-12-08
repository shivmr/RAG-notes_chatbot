# Notes Q&A Web Frontend

React + TypeScript + Vite web interface for **Ask Your Notes**.

## 1. Install Dependencies

```bash
cd frontend
npm install
```

> On Windows PowerShell, use `npm.cmd install` if `npm` script execution is restricted.

## 2. Configure the Backend URL

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

All HTTP calls and schemas live in `src/services/ragApi.ts`:

- `GET /health` -> `{ status, documents, ready_documents, chunks }`
- `GET /documents` -> `{ documents: [...] }`
- `POST /documents` (`multipart/form-data` `file`) -> `{ document_id, filename, status, chunk_count?, duplicate?, duplicate_reason?, message? }`
- `GET /documents/{document_id}/status` -> `{ document_id, status, chunk_count?, error? }`
- `DELETE /documents/{document_id}` & `DELETE /documents`
- `POST /query` (`{ question, document_ids? }`) -> `{ answer, sources: [{ citation_id, document_id, source, page, chunk_index, score, text }] }`

## 3. Run Both Backend & Frontend Together

From the repository root:

- **Windows PowerShell:** `./start.ps1`
- **macOS / Linux:** `./start.sh`

Or run the frontend alone on `http://127.0.0.1:5173`:

```bash
npm run dev
```
