/**
 * Isolated RAG Backend API Config & Client
 * ----------------------------------------
 * All HTTP endpoint URLs, request/response shapes, timeouts, and error handling
 * live in this module so you can adapt them to your real backend without
 * editing any React UI components.
 */

export type DocumentStatus =
  | "uploading"
  | "queued"
  | "chunking"
  | "processing"
  | "embedding"
  | "ready"
  | "failed";

export interface SourceReference {
  citationId: number;
  documentId: string | null;
  source: string;
  page: number | null;
  chunkIndex: number | null;
  score: number | null;
  text: string;
}

export interface FlashcardItem {
  question: string;
  answer: string;
  citationId: number | null;
  source: string | null;
  page: number | null;
}

export interface PersistedDocument {
  documentId: string;
  filename: string;
  sizeBytes: number;
  status: DocumentStatus;
  chunkCount: number | null;
  summary: string | null;
  piiRedactedCount: number;
  error: string | null;
}

export interface UploadDocumentResponse {
  documentId: string;
  filename: string;
  status: DocumentStatus;
  chunkCount: number | null;
  error: string | null;
  duplicate: boolean;
  duplicateReason: string | null;
  message: string | null;
}

export interface DocumentStatusResponse {
  documentId: string;
  status: DocumentStatus;
  chunkCount: number | null;
  summary: string | null;
  piiRedactedCount: number;
  error: string | null;
}

export interface HealthResponse {
  status: string;
  documents: number;
  readyDocuments: number;
  chunks: number;
  queueSize: number;
  encryptionAtRest: boolean;
  piiMasking: boolean;
}

export interface QueryResponse {
  answer: string;
  sources: SourceReference[];
}

export interface SummarizeResponse {
  summary: string;
  sources: SourceReference[];
}

export interface FlashcardsResponse {
  flashcards: FlashcardItem[];
  sources: SourceReference[];
}

export interface PersistedChatTurn {
  role: "user" | "assistant";
  content: string;
  sources?: SourceReference[];
}

export type RagErrorKind =
  | "validation"
  | "timeout"
  | "network"
  | "http"
  | "invalid_response";

export class RagApiError extends Error {
  readonly kind: RagErrorKind;
  readonly statusCode: number | null;

  constructor(
    message: string,
    kind: RagErrorKind,
    statusCode: number | null = null,
  ) {
    super(message);
    this.name = "RagApiError";
    this.kind = kind;
    this.statusCode = statusCode;
  }
}

function readEnvBaseUrl(): string {
  const metaEnv = (
    import.meta as unknown as { env?: Record<string, string | undefined> }
  ).env;
  const raw = metaEnv?.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";
  return raw.trim().replace(/\/+$/, "");
}

export const RAG_API_CONFIG = {
  baseUrl: readEnvBaseUrl(),
  endpoints: {
    health: "/health",
    listDocuments: "/documents",
    upload: "/documents",
    status: (documentId: string) =>
      `/documents/${encodeURIComponent(documentId)}/status`,
    deleteDocument: (documentId: string) =>
      `/documents/${encodeURIComponent(documentId)}`,
    clearDocuments: "/documents",
    query: "/query",
    chatHistory: (sessionId: string) =>
      `/chat/history?session_id=${encodeURIComponent(sessionId)}`,
    summarize: "/study/summarize",
    flashcards: "/study/flashcards",
  },
  timeoutsMs: {
    health: 4_000,
    upload: 45_000,
    status: 10_000,
    query: 60_000,
  },
  pollIntervalMs: 1_200,
  maxPollAttempts: 180,
  acceptedExtensions: [".pdf", ".md", ".txt"] as const,
  maxFileSizeBytes: 25 * 1024 * 1024,
} as const;

export function getFileExtension(filename: string): string {
  const dotIndex = filename.lastIndexOf(".");
  return dotIndex >= 0 ? filename.slice(dotIndex).toLowerCase() : "";
}

export function validateUploadFile(file: File): string | null {
  const ext = getFileExtension(file.name);
  const allowed: readonly string[] = RAG_API_CONFIG.acceptedExtensions;
  if (!ext || !allowed.includes(ext)) {
    const label = ext || "with no extension";
    return `Unsupported file type (${label}) for "${file.name}". Please upload ${allowed.join(", ")} files.`;
  }
  if (file.size === 0) {
    return `"${file.name}" is empty (0 bytes). Please choose a file with content.`;
  }
  if (file.size > RAG_API_CONFIG.maxFileSizeBytes) {
    const maxMb = Math.round(RAG_API_CONFIG.maxFileSizeBytes / (1024 * 1024));
    return `"${file.name}" is larger than the ${maxMb} MB limit.`;
  }
  return null;
}

export function validateQuestion(question: string): string | null {
  if (!question.trim()) {
    return "Please type a question before sending.";
  }
  return null;
}

function buildUrl(path: string, baseUrl: string = RAG_API_CONFIG.baseUrl): string {
  return `${baseUrl.replace(/\/+$/, "")}${path}`;
}

function normalizeStatus(raw: unknown, fallback: DocumentStatus): DocumentStatus {
  if (typeof raw !== "string") return fallback;
  const value = raw.trim().toLowerCase();
  if (
    value === "uploading" ||
    value === "queued" ||
    value === "chunking" ||
    value === "processing" ||
    value === "embedding" ||
    value === "ready" ||
    value === "failed"
  ) {
    return value;
  }
  if (value === "indexed" || value === "completed" || value === "done") {
    return "ready";
  }
  if (value === "pending" || value === "indexing") {
    return "processing";
  }
  if (value === "error") {
    return "failed";
  }
  return fallback;
}

async function parseErrorMessage(response: Response): Promise<string> {
  try {
    const text = await response.text();
    if (!text) {
      return `The server returned status ${response.status} (${response.statusText || "Error"}).`;
    }
    try {
      const data = JSON.parse(text) as Record<string, unknown>;
      const detail = data.detail ?? data.error ?? data.message;
      if (typeof detail === "string" && detail.trim()) {
        return detail.trim();
      }
    } catch {
      return text.slice(0, 240);
    }
    return `The server returned status ${response.status}.`;
  } catch {
    return `The server returned status ${response.status}.`;
  }
}

async function fetchJsonWithTimeout<T>(
  url: string,
  init: RequestInit,
  timeoutMs: number,
  baseUrl: string = RAG_API_CONFIG.baseUrl,
): Promise<T> {
  const controller = new AbortController();
  const timeoutId = globalThis.setTimeout(() => controller.abort(), timeoutMs);

  let response: Response;
  try {
    response = await fetch(url, { ...init, signal: controller.signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      const seconds = Math.round(timeoutMs / 1000);
      throw new RagApiError(
        `The request timed out after ${seconds}s. The backend may be busy or unreachable.`,
        "timeout",
      );
    }
    throw new RagApiError(
      `Could not connect to the RAG backend at ${baseUrl}. Make sure the backend server is running.`,
      "network",
    );
  } finally {
    globalThis.clearTimeout(timeoutId);
  }

  if (!response.ok) {
    const message = await parseErrorMessage(response);
    throw new RagApiError(message, "http", response.status);
  }

  try {
    return (await response.json()) as T;
  } catch {
    throw new RagApiError(
      "The backend returned an invalid response (expected JSON).",
      "invalid_response",
      response.status,
    );
  }
}

function userHeaders(userId?: string): Record<string, string> {
  return userId && userId.trim() ? { "X-User-Id": userId.trim() } : {};
}

export async function checkHealth(
  baseUrl: string = RAG_API_CONFIG.baseUrl,
  userId?: string,
): Promise<HealthResponse> {
  const raw = await fetchJsonWithTimeout<Record<string, unknown>>(
    buildUrl(RAG_API_CONFIG.endpoints.health, baseUrl),
    { method: "GET", headers: userHeaders(userId) },
    RAG_API_CONFIG.timeoutsMs.health,
    baseUrl,
  );
  return {
    status: String(raw.status ?? "ok"),
    documents: typeof raw.documents === "number" ? raw.documents : 0,
    readyDocuments:
      typeof raw.ready_documents === "number" ? raw.ready_documents : 0,
    chunks: typeof raw.chunks === "number" ? raw.chunks : 0,
    queueSize: typeof raw.queue_size === "number" ? raw.queue_size : 0,
    encryptionAtRest: Boolean(raw.encryption_at_rest),
    piiMasking: Boolean(raw.pii_masking),
  };
}

export async function fetchDocuments(
  baseUrl: string = RAG_API_CONFIG.baseUrl,
  userId?: string,
): Promise<PersistedDocument[]> {
  const raw = await fetchJsonWithTimeout<Record<string, unknown>>(
    buildUrl(RAG_API_CONFIG.endpoints.listDocuments, baseUrl),
    { method: "GET", headers: userHeaders(userId) },
    RAG_API_CONFIG.timeoutsMs.status,
    baseUrl,
  );
  const items = Array.isArray(raw.documents) ? raw.documents : [];
  return items.map((entry) => {
    const record = (entry && typeof entry === "object" ? entry : {}) as Record<
      string,
      unknown
    >;
    return {
      documentId: String(record.document_id ?? record.id ?? ""),
      filename: String(record.filename ?? "Untitled"),
      sizeBytes: typeof record.size_bytes === "number" ? record.size_bytes : 0,
      status: normalizeStatus(record.status, "ready"),
      chunkCount:
        typeof record.chunk_count === "number" ? record.chunk_count : null,
      summary: typeof record.summary === "string" ? record.summary : null,
      piiRedactedCount:
        typeof record.pii_redacted_count === "number"
          ? record.pii_redacted_count
          : 0,
      error: typeof record.error === "string" ? record.error : null,
    };
  });
}

export async function uploadDocument(
  file: File,
  baseUrl: string = RAG_API_CONFIG.baseUrl,
  userId?: string,
): Promise<UploadDocumentResponse> {
  const validationError = validateUploadFile(file);
  if (validationError) {
    throw new RagApiError(validationError, "validation");
  }

  const formData = new FormData();
  formData.append("file", file);

  const raw = await fetchJsonWithTimeout<Record<string, unknown>>(
    buildUrl(RAG_API_CONFIG.endpoints.upload, baseUrl),
    { method: "POST", body: formData, headers: userHeaders(userId) },
    RAG_API_CONFIG.timeoutsMs.upload,
    baseUrl,
  );

  const documentId = String(raw.document_id ?? raw.id ?? "").trim();
  if (!documentId) {
    throw new RagApiError(
      "Upload succeeded, but the backend did not return a document_id.",
      "invalid_response",
    );
  }

  return {
    documentId,
    filename: typeof raw.filename === "string" ? raw.filename : file.name,
    status: normalizeStatus(raw.status, "queued"),
    chunkCount: typeof raw.chunk_count === "number" ? raw.chunk_count : null,
    error: typeof raw.error === "string" ? raw.error : null,
    duplicate: Boolean(raw.duplicate),
    duplicateReason:
      typeof raw.duplicate_reason === "string" ? raw.duplicate_reason : null,
    message: typeof raw.message === "string" ? raw.message : null,
  };
}

export async function fetchDocumentStatus(
  documentId: string,
  baseUrl: string = RAG_API_CONFIG.baseUrl,
  userId?: string,
): Promise<DocumentStatusResponse> {
  const raw = await fetchJsonWithTimeout<Record<string, unknown>>(
    buildUrl(RAG_API_CONFIG.endpoints.status(documentId), baseUrl),
    { method: "GET", headers: userHeaders(userId) },
    RAG_API_CONFIG.timeoutsMs.status,
    baseUrl,
  );

  return {
    documentId: String(raw.document_id ?? raw.id ?? documentId),
    status: normalizeStatus(raw.status, "processing"),
    chunkCount: typeof raw.chunk_count === "number" ? raw.chunk_count : null,
    summary: typeof raw.summary === "string" ? raw.summary : null,
    piiRedactedCount:
      typeof raw.pii_redacted_count === "number" ? raw.pii_redacted_count : 0,
    error: typeof raw.error === "string" ? raw.error : null,
  };
}

export async function deleteDocument(
  documentId: string,
  baseUrl: string = RAG_API_CONFIG.baseUrl,
  userId?: string,
): Promise<void> {
  await fetchJsonWithTimeout<Record<string, unknown>>(
    buildUrl(RAG_API_CONFIG.endpoints.deleteDocument(documentId), baseUrl),
    { method: "DELETE", headers: userHeaders(userId) },
    RAG_API_CONFIG.timeoutsMs.status,
    baseUrl,
  );
}

export async function clearAllDocuments(
  baseUrl: string = RAG_API_CONFIG.baseUrl,
  userId?: string,
): Promise<void> {
  await fetchJsonWithTimeout<Record<string, unknown>>(
    buildUrl(RAG_API_CONFIG.endpoints.clearDocuments, baseUrl),
    { method: "DELETE", headers: userHeaders(userId) },
    RAG_API_CONFIG.timeoutsMs.status,
    baseUrl,
  );
}

function normalizeSource(item: unknown, index: number): SourceReference {
  const record = (item && typeof item === "object" ? item : {}) as Record<
    string,
    unknown
  >;
  const rawPage = record.page ?? record.page_number;
  const rawScore = record.score ?? record.similarity;
  const rawChunkIdx = record.chunk_index ?? record.chunk_id;

  return {
    citationId:
      typeof record.citation_id === "number" ? record.citation_id : index + 1,
    documentId:
      typeof record.document_id === "string" ? record.document_id : null,
    source: String(
      record.source ?? record.filename ?? record.document ?? "Unknown document",
    ),
    page: typeof rawPage === "number" ? rawPage : null,
    chunkIndex: typeof rawChunkIdx === "number" ? rawChunkIdx : null,
    score: typeof rawScore === "number" ? rawScore : null,
    text: String(record.text ?? record.passage ?? record.content ?? ""),
  };
}

export async function queryRag(
  question: string,
  baseUrl: string = RAG_API_CONFIG.baseUrl,
  documentIds?: string[] | null,
  sessionId?: string,
  userId?: string,
): Promise<QueryResponse> {
  const validationError = validateQuestion(question);
  if (validationError) {
    throw new RagApiError(validationError, "validation");
  }

  const payload: Record<string, unknown> = { question: question.trim() };
  if (documentIds !== undefined && documentIds !== null) {
    payload.document_ids = documentIds;
  }
  if (sessionId) {
    payload.session_id = sessionId;
  }

  const raw = await fetchJsonWithTimeout<Record<string, unknown>>(
    buildUrl(RAG_API_CONFIG.endpoints.query, baseUrl),
    {
      method: "POST",
      headers: { "Content-Type": "application/json", ...userHeaders(userId) },
      body: JSON.stringify(payload),
    },
    RAG_API_CONFIG.timeoutsMs.query,
    baseUrl,
  );

  const answer = typeof raw.answer === "string" ? raw.answer.trim() : "";
  if (!answer) {
    throw new RagApiError(
      "The backend did not return an answer.",
      "invalid_response",
    );
  }

  const rawSources = Array.isArray(raw.sources)
    ? raw.sources
    : Array.isArray(raw.references)
      ? raw.references
      : [];

  return {
    answer,
    sources: rawSources.map(normalizeSource),
  };
}

export async function fetchChatHistory(
  sessionId: string,
  baseUrl: string = RAG_API_CONFIG.baseUrl,
  userId?: string,
): Promise<PersistedChatTurn[]> {
  const raw = await fetchJsonWithTimeout<Record<string, unknown>>(
    buildUrl(RAG_API_CONFIG.endpoints.chatHistory(sessionId), baseUrl),
    { method: "GET", headers: userHeaders(userId) },
    RAG_API_CONFIG.timeoutsMs.status,
    baseUrl,
  );
  const list = Array.isArray(raw.messages) ? raw.messages : [];
  return list.map((item) => {
    const rec = (item && typeof item === "object" ? item : {}) as Record<
      string,
      unknown
    >;
    const rawSources = Array.isArray(rec.sources) ? rec.sources : undefined;
    return {
      role: rec.role === "user" ? "user" : "assistant",
      content: String(rec.content ?? ""),
      sources: rawSources ? rawSources.map(normalizeSource) : undefined,
    };
  });
}

export async function clearChatHistory(
  sessionId: string,
  baseUrl: string = RAG_API_CONFIG.baseUrl,
  userId?: string,
): Promise<void> {
  await fetchJsonWithTimeout<Record<string, unknown>>(
    buildUrl(RAG_API_CONFIG.endpoints.chatHistory(sessionId), baseUrl),
    { method: "DELETE", headers: userHeaders(userId) },
    RAG_API_CONFIG.timeoutsMs.status,
    baseUrl,
  );
}

export async function summarizeDocuments(
  documentIds?: string[] | null,
  baseUrl: string = RAG_API_CONFIG.baseUrl,
  userId?: string,
): Promise<SummarizeResponse> {
  const payload: Record<string, unknown> = {};
  if (documentIds !== undefined && documentIds !== null) {
    payload.document_ids = documentIds;
  }
  const raw = await fetchJsonWithTimeout<Record<string, unknown>>(
    buildUrl(RAG_API_CONFIG.endpoints.summarize, baseUrl),
    {
      method: "POST",
      headers: { "Content-Type": "application/json", ...userHeaders(userId) },
      body: JSON.stringify(payload),
    },
    RAG_API_CONFIG.timeoutsMs.query,
    baseUrl,
  );
  const rawSources = Array.isArray(raw.sources) ? raw.sources : [];
  return {
    summary: String(raw.summary ?? ""),
    sources: rawSources.map(normalizeSource),
  };
}

export async function generateFlashcards(
  documentIds?: string[] | null,
  count: number = 5,
  baseUrl: string = RAG_API_CONFIG.baseUrl,
  userId?: string,
): Promise<FlashcardsResponse> {
  const payload: Record<string, unknown> = { count };
  if (documentIds !== undefined && documentIds !== null) {
    payload.document_ids = documentIds;
  }
  const raw = await fetchJsonWithTimeout<Record<string, unknown>>(
    buildUrl(RAG_API_CONFIG.endpoints.flashcards, baseUrl),
    {
      method: "POST",
      headers: { "Content-Type": "application/json", ...userHeaders(userId) },
      body: JSON.stringify(payload),
    },
    RAG_API_CONFIG.timeoutsMs.query,
    baseUrl,
  );
  const rawCards = Array.isArray(raw.flashcards) ? raw.flashcards : [];
  const rawSources = Array.isArray(raw.sources) ? raw.sources : [];
  return {
    flashcards: rawCards.map((c) => {
      const rec = (c && typeof c === "object" ? c : {}) as Record<
        string,
        unknown
      >;
      return {
        question: String(rec.question ?? ""),
        answer: String(rec.answer ?? ""),
        citationId:
          typeof rec.citation_id === "number" ? rec.citation_id : null,
        source: typeof rec.source === "string" ? rec.source : null,
        page: typeof rec.page === "number" ? rec.page : null,
      };
    }),
    sources: rawSources.map(normalizeSource),
  };
}
