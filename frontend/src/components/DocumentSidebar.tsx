import { useRef, useState, type ChangeEvent, type DragEvent } from "react";
import { RAG_API_CONFIG, type DocumentStatus } from "../services/ragApi";

export interface SessionDocument {
  localId: string;
  documentId: string | null;
  filename: string;
  sizeBytes: number;
  status: DocumentStatus;
  chunkCount: number | null;
  summary: string | null;
  piiRedactedCount: number;
  errorMessage: string | null;
  file?: File;
}

interface DocumentSidebarProps {
  documents: SessionDocument[];
  selectedDocIds: Set<string>;
  uploadBannerError: string | null;
  uploadNotice: string | null;
  onDismissBannerError: () => void;
  onDismissNotice: () => void;
  onFilesSelected: (files: File[]) => void;
  onRetryDocument: (localId: string) => void;
  onRemoveDocument: (localId: string) => void;
  onClearAllDocuments: () => void;
  onToggleDocSelection: (documentId: string) => void;
  onSelectAllReady: () => void;
  onSelectNone: () => void;
  onSummarizeDocument: (documentId: string, filename: string) => void;
}

const STATUS_LABELS: Record<DocumentStatus, string> = {
  uploading: "Uploading",
  queued: "Queued",
  chunking: "Chunking",
  processing: "Processing",
  embedding: "Embedding",
  ready: "Ready",
  failed: "Failed",
};

const ACTIVE_STATUSES: ReadonlySet<DocumentStatus> = new Set([
  "uploading",
  "queued",
  "chunking",
  "processing",
  "embedding",
]);

function formatFileSize(bytes: number): string {
  if (bytes <= 0) return "Stored";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function DocumentSidebar({
  documents,
  selectedDocIds,
  uploadBannerError,
  uploadNotice,
  onDismissBannerError,
  onDismissNotice,
  onFilesSelected,
  onRetryDocument,
  onRemoveDocument,
  onClearAllDocuments,
  onToggleDocSelection,
  onSelectAllReady,
  onSelectNone,
  onSummarizeDocument,
}: DocumentSidebarProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [expandedSummaries, setExpandedSummaries] = useState<Set<string>>(
    new Set(),
  );

  const readyDocs = documents.filter(
    (d) => d.status === "ready" && d.documentId !== null,
  );
  const workingCount = documents.filter((d) =>
    ACTIVE_STATUSES.has(d.status),
  ).length;
  const failedCount = documents.filter((d) => d.status === "failed").length;

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const selected = event.target.files ? Array.from(event.target.files) : [];
    if (selected.length > 0) {
      onFilesSelected(selected);
    }
    event.target.value = "";
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsDragging(false);
    const dropped = Array.from(event.dataTransfer.files);
    if (dropped.length > 0) {
      onFilesSelected(dropped);
    }
  }

  function toggleSummary(localId: string) {
    setExpandedSummaries((prev) => {
      const next = new Set(prev);
      if (next.has(localId)) next.delete(localId);
      else next.add(localId);
      return next;
    });
  }

  return (
    <aside className="sidebar" aria-label="Document upload and status">
      <div className="sidebar-header">
        <h2>Documents</h2>
        <p className="muted-text">
          Upload {RAG_API_CONFIG.acceptedExtensions.join(", ")} files (batch
          queue supported). Check files to scope search.
        </p>
      </div>

      <div
        className={`upload-dropzone ${isDragging ? "is-dragging" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
      >
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept={RAG_API_CONFIG.acceptedExtensions.join(",")}
          onChange={handleFileChange}
          className="visually-hidden"
          aria-label="Choose documents to upload"
        />
        <button
          type="button"
          className="primary-button upload-button"
          onClick={() => fileInputRef.current?.click()}
        >
          + Upload Documents
        </button>
        <span className="dropzone-hint">
          Drag &amp; drop 1–15 PDFs or notes (encrypted &amp; PII-masked)
        </span>
      </div>

      {uploadBannerError && (
        <div className="alert alert-error" role="alert">
          <div className="alert-body">{uploadBannerError}</div>
          <button
            type="button"
            className="alert-close"
            onClick={onDismissBannerError}
            aria-label="Dismiss upload error"
          >
            ×
          </button>
        </div>
      )}

      {uploadNotice && (
        <div className="alert alert-warning" role="status">
          <div className="alert-body">{uploadNotice}</div>
          <button
            type="button"
            className="alert-close"
            onClick={onDismissNotice}
            aria-label="Dismiss notice"
          >
            ×
          </button>
        </div>
      )}

      <div className="doc-list-header">
        <span>Knowledge Base ({documents.length})</span>
        {documents.length > 0 && (
          <button
            type="button"
            className="link-button muted-link"
            onClick={onClearAllDocuments}
          >
            Clear All
          </button>
        )}
      </div>

      {documents.length > 0 && (
        <div className="doc-filter-bar">
          <span className="doc-summary">
            {readyDocs.length} ready
            {workingCount > 0 ? ` · ${workingCount} working` : ""}
            {failedCount > 0 ? ` · ${failedCount} failed` : ""}
          </span>
          {readyDocs.length > 0 && (
            <div className="filter-actions">
              <button
                type="button"
                className="link-button"
                onClick={onSelectAllReady}
              >
                All ({readyDocs.length})
              </button>
              <span aria-hidden="true">·</span>
              <button
                type="button"
                className="link-button muted-link"
                onClick={onSelectNone}
              >
                None
              </button>
            </div>
          )}
        </div>
      )}

      {documents.length === 0 ? (
        <div className="empty-docs">
          <p>No documents indexed yet.</p>
          <p className="muted-text">
            Uploaded files are encrypted at rest and stay available after
            restarts.
          </p>
        </div>
      ) : (
        <ul className="doc-list">
          {documents.map((doc) => {
            const isReady = doc.status === "ready" && doc.documentId !== null;
            const isChecked =
              isReady &&
              doc.documentId !== null &&
              selectedDocIds.has(doc.documentId);
            const isActive = ACTIVE_STATUSES.has(doc.status);
            const summaryOpen = expandedSummaries.has(doc.localId);

            return (
              <li key={doc.localId} className={`doc-card status-${doc.status}`}>
                <div className="doc-card-top">
                  <div className="doc-title-wrap">
                    {isReady && doc.documentId && (
                      <input
                        type="checkbox"
                        className="doc-checkbox"
                        checked={isChecked}
                        onChange={() => onToggleDocSelection(doc.documentId!)}
                        aria-label={`Include ${doc.filename} in search`}
                      />
                    )}
                    <span className="doc-name" title={doc.filename}>
                      {doc.filename}
                    </span>
                  </div>
                  <span className={`status-badge badge-${doc.status}`}>
                    {isActive && (
                      <span className="spinner-dot" aria-hidden="true" />
                    )}
                    {STATUS_LABELS[doc.status]}
                  </span>
                </div>

                {isActive && (
                  <div className="stage-stepper" aria-label="Processing progress">
                    <span
                      className={
                        doc.status === "uploading" ? "stage active" : "stage done"
                      }
                    >
                      Upload
                    </span>
                    <span>→</span>
                    <span
                      className={
                        doc.status === "queued"
                          ? "stage active"
                          : doc.status === "chunking" ||
                              doc.status === "processing" ||
                              doc.status === "embedding"
                            ? "stage done"
                            : "stage"
                      }
                    >
                      Queue
                    </span>
                    <span>→</span>
                    <span
                      className={
                        doc.status === "chunking" || doc.status === "processing"
                          ? "stage active"
                          : doc.status === "embedding"
                            ? "stage done"
                            : "stage"
                      }
                    >
                      Chunk
                    </span>
                    <span>→</span>
                    <span
                      className={
                        doc.status === "embedding" ? "stage active" : "stage"
                      }
                    >
                      Embed
                    </span>
                  </div>
                )}

                <div className="doc-meta-row">
                  <div className="doc-meta">
                    <span>{formatFileSize(doc.sizeBytes)}</span>
                    {doc.status === "ready" && doc.chunkCount !== null && (
                      <span>· {doc.chunkCount} passages</span>
                    )}
                    {doc.piiRedactedCount > 0 && (
                      <span className="pii-pill">
                        {doc.piiRedactedCount} PII masked
                      </span>
                    )}
                  </div>
                  {doc.status !== "failed" && !isActive && (
                    <div className="doc-card-actions">
                      {isReady && doc.documentId && (
                        <button
                          type="button"
                          className="link-button"
                          onClick={() =>
                            onSummarizeDocument(doc.documentId!, doc.filename)
                          }
                        >
                          Summarize
                        </button>
                      )}
                      {doc.summary && (
                        <button
                          type="button"
                          className="link-button muted-link"
                          onClick={() => toggleSummary(doc.localId)}
                        >
                          {summaryOpen ? "Hide" : "Summary"}
                        </button>
                      )}
                      <button
                        type="button"
                        className="link-button muted-link"
                        onClick={() => onRemoveDocument(doc.localId)}
                      >
                        Remove
                      </button>
                    </div>
                  )}
                </div>

                {summaryOpen && doc.summary && (
                  <div className="doc-summary-box">{doc.summary}</div>
                )}

                {doc.status === "failed" && (
                  <div className="doc-error-box" role="alert">
                    <p className="doc-error-text">
                      {doc.errorMessage ?? "Upload or indexing failed."}
                    </p>
                    <div className="doc-actions">
                      {doc.file && (
                        <button
                          type="button"
                          className="link-button"
                          onClick={() => onRetryDocument(doc.localId)}
                        >
                          Retry upload
                        </button>
                      )}
                      <button
                        type="button"
                        className="link-button muted-link"
                        onClick={() => onRemoveDocument(doc.localId)}
                      >
                        Remove
                      </button>
                    </div>
                  </div>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </aside>
  );
}
