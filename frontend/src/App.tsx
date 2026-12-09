import { useCallback, useEffect, useRef, useState } from "react";
import { ChatPanel, type ChatMessage } from "./components/ChatPanel";
import {
  DocumentSidebar,
  type SessionDocument,
} from "./components/DocumentSidebar";
import {
  RAG_API_CONFIG,
  RagApiError,
  checkHealth,
  clearAllDocuments,
  clearChatHistory,
  deleteDocument,
  fetchChatHistory,
  fetchDocumentStatus,
  fetchDocuments,
  generateFlashcards,
  queryRag,
  summarizeDocuments,
  uploadDocument,
  validateUploadFile,
  type DocumentStatus,
  type HealthResponse,
} from "./services/ragApi";

function makeId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

function getOrCreateSessionId(): string {
  const key = "ask_your_notes_session_id";
  try {
    const existing = window.localStorage.getItem(key);
    if (existing) return existing;
    const created = `sess_${makeId()}`;
    window.localStorage.setItem(key, created);
    return created;
  } catch {
    return `sess_${makeId()}`;
  }
}

function getFriendlyError(error: unknown, fallback: string): string {
  if (error instanceof RagApiError || error instanceof Error) {
    return error.message || fallback;
  }
  return fallback;
}

const POLLING_STATUSES: ReadonlySet<DocumentStatus> = new Set([
  "uploading",
  "queued",
  "chunking",
  "processing",
  "embedding",
]);

export default function App() {
  const [userId, setUserId] = useState("default_user");
  const [sessionId] = useState(getOrCreateSessionId);
  const [documents, setDocuments] = useState<SessionDocument[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<Set<string>>(new Set());
  const [uploadBannerError, setUploadBannerError] = useState<string | null>(
    null,
  );
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isAnswering, setIsAnswering] = useState(false);
  const [backendOnline, setBackendOnline] = useState(false);
  const [healthInfo, setHealthInfo] = useState<HealthResponse | null>(null);

  const pollTimersRef = useRef<Map<string, number>>(new Map());
  const isMountedRef = useRef(true);

  const clearPollTimer = useCallback((localId: string) => {
    const existing = pollTimersRef.current.get(localId);
    if (existing !== undefined) {
      window.clearTimeout(existing);
      pollTimersRef.current.delete(localId);
    }
  }, []);

  const updateDocument = useCallback(
    (localId: string, updater: (doc: SessionDocument) => SessionDocument) => {
      setDocuments((prev) =>
        prev.map((doc) => (doc.localId === localId ? updater(doc) : doc)),
      );
    },
    [],
  );

  const scheduleStatusPoll = useCallback(
    (
      localId: string,
      documentId: string,
      activeUserId: string,
      attempt: number = 0,
    ) => {
      clearPollTimer(localId);
      const timerId = window.setTimeout(async () => {
        if (!isMountedRef.current) return;

        if (attempt >= RAG_API_CONFIG.maxPollAttempts) {
          updateDocument(localId, (doc) => ({
            ...doc,
            status: "failed",
            errorMessage:
              "Processing took too long and timed out. Please try uploading again.",
          }));
          return;
        }

        try {
          const statusRes = await fetchDocumentStatus(
            documentId,
            RAG_API_CONFIG.baseUrl,
            activeUserId,
          );
          if (!isMountedRef.current) return;

          if (statusRes.status === "ready") {
            updateDocument(localId, (doc) => ({
              ...doc,
              status: "ready",
              chunkCount: statusRes.chunkCount ?? doc.chunkCount,
              summary: statusRes.summary ?? doc.summary,
              piiRedactedCount: statusRes.piiRedactedCount,
              errorMessage: null,
            }));
            setSelectedDocIds((prev) => {
              const next = new Set(prev);
              next.add(documentId);
              return next;
            });
            return;
          }

          if (statusRes.status === "failed") {
            updateDocument(localId, (doc) => ({
              ...doc,
              status: "failed",
              errorMessage:
                statusRes.error ?? "The backend could not index this file.",
            }));
            return;
          }

          updateDocument(localId, (doc) => ({
            ...doc,
            status: statusRes.status,
            chunkCount: statusRes.chunkCount ?? doc.chunkCount,
            piiRedactedCount: statusRes.piiRedactedCount,
          }));
          scheduleStatusPoll(localId, documentId, activeUserId, attempt + 1);
        } catch (error) {
          if (!isMountedRef.current) return;
          updateDocument(localId, (doc) => ({
            ...doc,
            status: "failed",
            errorMessage: getFriendlyError(
              error,
              "Lost connection while checking document status.",
            ),
          }));
        }
      }, RAG_API_CONFIG.pollIntervalMs);

      pollTimersRef.current.set(localId, timerId);
    },
    [clearPollTimer, updateDocument],
  );

  const refreshStateFromServer = useCallback(
    async (activeUserId: string) => {
      try {
        const [persisted, history] = await Promise.all([
          fetchDocuments(RAG_API_CONFIG.baseUrl, activeUserId),
          fetchChatHistory(
            `${activeUserId}:${sessionId}`,
            RAG_API_CONFIG.baseUrl,
            activeUserId,
          ),
        ]);
        if (!isMountedRef.current) return;

        const mapped: SessionDocument[] = persisted.map((item) => ({
          localId: item.documentId,
          documentId: item.documentId,
          filename: item.filename,
          sizeBytes: item.sizeBytes,
          status: item.status,
          chunkCount: item.chunkCount,
          summary: item.summary,
          piiRedactedCount: item.piiRedactedCount,
          errorMessage: item.error,
        }));
        setDocuments(mapped);

        const readyIds = mapped
          .filter((d) => d.status === "ready" && d.documentId !== null)
          .map((d) => d.documentId!);
        setSelectedDocIds(new Set(readyIds));

        setMessages(
          history.map((turn, idx) => ({
            id: `hist-${idx}-${makeId()}`,
            role: turn.role,
            content: turn.content,
            sources: turn.sources,
          })),
        );

        for (const doc of mapped) {
          if (doc.documentId && POLLING_STATUSES.has(doc.status)) {
            scheduleStatusPoll(doc.localId, doc.documentId, activeUserId, 0);
          }
        }
      } catch {
        // Handled by health polling
      }
    },
    [scheduleStatusPoll, sessionId],
  );

  useEffect(() => {
    isMountedRef.current = true;
    let active = true;

    async function pollHealth(loadInitial: boolean) {
      try {
        const info = await checkHealth(RAG_API_CONFIG.baseUrl, userId);
        if (!active || !isMountedRef.current) return;
        setBackendOnline(true);
        setHealthInfo(info);
        if (loadInitial) {
          void refreshStateFromServer(userId);
        }
      } catch {
        if (!active || !isMountedRef.current) return;
        setBackendOnline(false);
        setHealthInfo(null);
      }
    }

    void pollHealth(true);
    const intervalId = window.setInterval(() => void pollHealth(false), 12_000);
    const onFocus = () => void pollHealth(false);
    window.addEventListener("focus", onFocus);

    const timers = pollTimersRef.current;
    return () => {
      active = false;
      isMountedRef.current = false;
      window.clearInterval(intervalId);
      window.removeEventListener("focus", onFocus);
      for (const timerId of timers.values()) {
        window.clearTimeout(timerId);
      }
      timers.clear();
    };
  }, [refreshStateFromServer, userId]);

  async function startUpload(localId: string, file: File) {
    try {
      const result = await uploadDocument(file, RAG_API_CONFIG.baseUrl, userId);
      if (!isMountedRef.current) return;

      if (result.duplicate && result.message) {
        setUploadNotice(result.message);
      }

      if (result.duplicateReason === "identical_content") {
        setDocuments((prev) => prev.filter((doc) => doc.localId !== localId));
        setSelectedDocIds((prev) => {
          const next = new Set(prev);
          next.add(result.documentId);
          return next;
        });
        return;
      }

      updateDocument(localId, (doc) => ({
        ...doc,
        documentId: result.documentId,
        filename: result.filename,
        status: result.status,
        chunkCount: result.chunkCount,
        errorMessage: result.error,
      }));

      if (result.status === "ready") {
        setSelectedDocIds((prev) => {
          const next = new Set(prev);
          next.add(result.documentId);
          return next;
        });
      } else if (POLLING_STATUSES.has(result.status)) {
        scheduleStatusPoll(localId, result.documentId, userId, 0);
      }
    } catch (error) {
      if (!isMountedRef.current) return;
      const message = getFriendlyError(
        error,
        `Failed to upload "${file.name}".`,
      );
      setUploadBannerError(message);
      updateDocument(localId, (doc) => ({
        ...doc,
        status: "failed",
        errorMessage: message,
      }));
    }
  }

  function handleFilesSelected(files: File[]) {
    const errors: string[] = [];
    const validFiles: File[] = [];

    for (const file of files) {
      const validationError = validateUploadFile(file);
      if (validationError) {
        errors.push(validationError);
      } else {
        validFiles.push(file);
      }
    }

    setUploadBannerError(errors.length > 0 ? errors.join(" ") : null);
    setUploadNotice(null);

    if (validFiles.length === 0) return;

    const newEntries: SessionDocument[] = validFiles.map((file) => ({
      localId: makeId(),
      documentId: null,
      filename: file.name,
      sizeBytes: file.size,
      status: "uploading",
      chunkCount: null,
      summary: null,
      piiRedactedCount: 0,
      errorMessage: null,
      file,
    }));

    setDocuments((prev) => [...newEntries, ...prev]);
    for (const entry of newEntries) {
      if (entry.file) {
        void startUpload(entry.localId, entry.file);
      }
    }
  }

  function handleRetryDocument(localId: string) {
    const target = documents.find((d) => d.localId === localId);
    if (!target?.file) return;

    setUploadBannerError(null);
    updateDocument(localId, (doc) => ({
      ...doc,
      status: "uploading",
      errorMessage: null,
    }));
    void startUpload(localId, target.file);
  }

  async function handleRemoveDocument(localId: string) {
    clearPollTimer(localId);
    const target = documents.find((d) => d.localId === localId);
    setDocuments((prev) => prev.filter((doc) => doc.localId !== localId));

    if (target?.documentId) {
      const docId = target.documentId;
      setSelectedDocIds((prev) => {
        const next = new Set(prev);
        next.delete(docId);
        return next;
      });
      try {
        await deleteDocument(docId, RAG_API_CONFIG.baseUrl, userId);
      } catch (error) {
        setUploadBannerError(
          getFriendlyError(error, `Failed to remove "${target.filename}".`),
        );
      }
    }
  }

  async function handleClearAllDocuments() {
    for (const doc of documents) {
      clearPollTimer(doc.localId);
    }
    try {
      await clearAllDocuments(RAG_API_CONFIG.baseUrl, userId);
      setDocuments([]);
      setSelectedDocIds(new Set());
      setUploadNotice(null);
    } catch (error) {
      setUploadBannerError(
        getFriendlyError(error, "Failed to clear indexed documents."),
      );
    }
  }

  function handleToggleDocSelection(documentId: string) {
    setSelectedDocIds((prev) => {
      const next = new Set(prev);
      if (next.has(documentId)) {
        next.delete(documentId);
      } else {
        next.add(documentId);
      }
      return next;
    });
  }

  function handleSelectAllReady() {
    const readyIds = documents
      .filter((d) => d.status === "ready" && d.documentId !== null)
      .map((d) => d.documentId!);
    setSelectedDocIds(new Set(readyIds));
  }

  function handleSelectNone() {
    setSelectedDocIds(new Set());
  }

  function getScopedIds(): string[] | null {
    const readyIds = documents
      .filter((d) => d.status === "ready" && d.documentId !== null)
      .map((d) => d.documentId!);
    if (readyIds.length > 0 && selectedDocIds.size < readyIds.length) {
      return Array.from(selectedDocIds);
    }
    return null;
  }

  async function handleAskQuestion(question: string) {
    const userMessage: ChatMessage = {
      id: makeId(),
      role: "user",
      content: question,
    };
    setMessages((prev) => [...prev, userMessage]);
    setIsAnswering(true);

    try {
      const result = await queryRag(
        question,
        RAG_API_CONFIG.baseUrl,
        getScopedIds(),
        `${userId}:${sessionId}`,
        userId,
      );
      if (!isMountedRef.current) return;

      setMessages((prev) => [
        ...prev,
        {
          id: makeId(),
          role: "assistant",
          content: result.answer,
          sources: result.sources,
        },
      ]);
    } catch (error) {
      if (!isMountedRef.current) return;
      setMessages((prev) => [
        ...prev,
        {
          id: makeId(),
          role: "assistant",
          content: "",
          errorMessage: getFriendlyError(
            error,
            "Something went wrong while fetching the answer.",
          ),
          retryQuestion: question,
        },
      ]);
    } finally {
      if (isMountedRef.current) {
        setIsAnswering(false);
      }
    }
  }

  async function handleSummarize(docIds?: string[] | null, label?: string) {
    const promptLabel = label
      ? `Summarize "${label}"`
      : "Summarize selected documents";
    setMessages((prev) => [
      ...prev,
      { id: makeId(), role: "user", content: promptLabel },
    ]);
    setIsAnswering(true);

    try {
      const targetIds = docIds !== undefined ? docIds : getScopedIds();
      const res = await summarizeDocuments(
        targetIds,
        RAG_API_CONFIG.baseUrl,
        userId,
      );
      if (!isMountedRef.current) return;
      setMessages((prev) => [
        ...prev,
        {
          id: makeId(),
          role: "assistant",
          content: res.summary,
          sources: res.sources,
        },
      ]);
    } catch (error) {
      if (!isMountedRef.current) return;
      setMessages((prev) => [
        ...prev,
        {
          id: makeId(),
          role: "assistant",
          content: "",
          errorMessage: getFriendlyError(error, "Failed to summarize documents."),
        },
      ]);
    } finally {
      if (isMountedRef.current) setIsAnswering(false);
    }
  }

  async function handleGenerateFlashcards() {
    setMessages((prev) => [
      ...prev,
      {
        id: makeId(),
        role: "user",
        content: "Generate flashcards from selected documents",
      },
    ]);
    setIsAnswering(true);

    try {
      const res = await generateFlashcards(
        getScopedIds(),
        5,
        RAG_API_CONFIG.baseUrl,
        userId,
      );
      if (!isMountedRef.current) return;
      setMessages((prev) => [
        ...prev,
        {
          id: makeId(),
          role: "assistant",
          content: `Generated ${res.flashcards.length} flashcards from your notes:`,
          flashcards: res.flashcards,
          sources: res.sources,
        },
      ]);
    } catch (error) {
      if (!isMountedRef.current) return;
      setMessages((prev) => [
        ...prev,
        {
          id: makeId(),
          role: "assistant",
          content: "",
          errorMessage: getFriendlyError(
            error,
            "Failed to generate flashcards.",
          ),
        },
      ]);
    } finally {
      if (isMountedRef.current) setIsAnswering(false);
    }
  }

  async function handleClearChat() {
    setMessages([]);
    try {
      await clearChatHistory(
        `${userId}:${sessionId}`,
        RAG_API_CONFIG.baseUrl,
        userId,
      );
    } catch {
      // Ignore if offline
    }
  }

  const readyDocs = documents.filter(
    (d) => d.status === "ready" && d.documentId !== null,
  );
  const selectedReadyCount = readyDocs.filter(
    (d) => d.documentId && selectedDocIds.has(d.documentId),
  ).length;

  return (
    <div className="app-shell">
      <DocumentSidebar
        documents={documents}
        selectedDocIds={selectedDocIds}
        uploadBannerError={uploadBannerError}
        uploadNotice={uploadNotice}
        onDismissBannerError={() => setUploadBannerError(null)}
        onDismissNotice={() => setUploadNotice(null)}
        onFilesSelected={handleFilesSelected}
        onRetryDocument={handleRetryDocument}
        onRemoveDocument={handleRemoveDocument}
        onClearAllDocuments={handleClearAllDocuments}
        onToggleDocSelection={handleToggleDocSelection}
        onSelectAllReady={handleSelectAllReady}
        onSelectNone={handleSelectNone}
        onSummarizeDocument={(docId, name) => void handleSummarize([docId], name)}
      />
      <ChatPanel
        messages={messages}
        isAnswering={isAnswering}
        readyCount={readyDocs.length}
        selectedCount={selectedReadyCount}
        backendOnline={backendOnline}
        healthInfo={healthInfo}
        userId={userId}
        onUserIdChange={(nextUser) => {
          setUserId(nextUser);
        }}
        onAskQuestion={handleAskQuestion}
        onSummarizeSelected={() => void handleSummarize()}
        onGenerateFlashcards={() => void handleGenerateFlashcards()}
        onClearChat={() => void handleClearChat()}
      />
    </div>
  );
}
