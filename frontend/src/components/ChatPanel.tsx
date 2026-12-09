import {
  Fragment,
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from "react";
import {
  RAG_API_CONFIG,
  validateQuestion,
  type FlashcardItem,
  type HealthResponse,
  type SourceReference,
} from "../services/ragApi";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: SourceReference[];
  flashcards?: FlashcardItem[];
  errorMessage?: string;
  retryQuestion?: string;
}

interface ActivePassage {
  messageId: string;
  source: SourceReference;
}

interface ChatPanelProps {
  messages: ChatMessage[];
  isAnswering: boolean;
  readyCount: number;
  selectedCount: number;
  backendOnline: boolean;
  healthInfo: HealthResponse | null;
  userId: string;
  onUserIdChange: (userId: string) => void;
  onAskQuestion: (question: string) => void;
  onSummarizeSelected: () => void;
  onGenerateFlashcards: () => void;
  onClearChat: () => void;
}

const PROMPT_STUDY_ACTIONS = [
  {
    label: "Generate Key Terms",
    prompt:
      "List the most important key terms and concise definitions from the selected notes.",
  },
  {
    label: "Create Short Practice Questions",
    prompt:
      "Create 5 short practice questions with brief answers strictly from the selected notes.",
  },
  {
    label: "Explain Like a Cheat Sheet",
    prompt:
      "Summarize the selected notes as a clean, scannable study cheat sheet with bullet points.",
  },
] as const;

function formatScore(score: number): string {
  return `${Math.round(score * 100)}% match`;
}

export function ChatPanel({
  messages,
  isAnswering,
  readyCount,
  selectedCount,
  backendOnline,
  healthInfo,
  userId,
  onUserIdChange,
  onAskQuestion,
  onSummarizeSelected,
  onGenerateFlashcards,
  onClearChat,
}: ChatPanelProps) {
  const [question, setQuestion] = useState("");
  const [inputError, setInputError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [activePassage, setActivePassage] = useState<ActivePassage | null>(null);
  const [revealedCards, setRevealedCards] = useState<Set<string>>(new Set());
  const threadEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    threadEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isAnswering]);

  function submitQuestion(textToAsk: string = question) {
    if (isAnswering) return;
    const validationError = validateQuestion(textToAsk);
    if (validationError) {
      setInputError(validationError);
      return;
    }
    if (readyCount > 0 && selectedCount === 0) {
      setInputError(
        "Select at least one Ready document on the left before asking a question.",
      );
      return;
    }
    setInputError(null);
    const trimmed = textToAsk.trim();
    if (textToAsk === question) {
      setQuestion("");
    }
    onAskQuestion(trimmed);
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    submitQuestion();
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitQuestion();
    }
  }

  async function handleCopyAnswer(messageId: string, text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(messageId);
      window.setTimeout(() => {
        setCopiedId((curr) => (curr === messageId ? null : curr));
      }, 1500);
    } catch {
      setCopiedId(null);
    }
  }

  function toggleCardReveal(cardKey: string) {
    setRevealedCards((prev) => {
      const next = new Set(prev);
      if (next.has(cardKey)) next.delete(cardKey);
      else next.add(cardKey);
      return next;
    });
  }

  function renderCitedText(msg: ChatMessage) {
    const sources = msg.sources ?? [];
    if (sources.length === 0) {
      return msg.content;
    }
    const parts = msg.content.split(/(\[\d+(?:\s*,\s*\d+)*\])/g);
    return parts.map((part, index) => {
      const groupMatch = /^\[(\d+(?:\s*,\s*\d+)*)\]$/.exec(part);
      if (!groupMatch) {
        return <Fragment key={index}>{part}</Fragment>;
      }
      const nums = groupMatch[1].split(",").map((n) => Number(n.trim()));
      return (
        <Fragment key={index}>
          {nums.map((citationNum, subIdx) => {
            const source =
              sources.find((s) => s.citationId === citationNum) ??
              sources[citationNum - 1];
            if (!source) {
              return <Fragment key={subIdx}>[{citationNum}]</Fragment>;
            }
            const isSelected =
              activePassage?.messageId === msg.id &&
              activePassage.source.citationId === source.citationId;
            return (
              <button
                key={subIdx}
                type="button"
                className={`citation-chip ${isSelected ? "is-active" : ""}`}
                onClick={() => setActivePassage({ messageId: msg.id, source })}
                title={`View passage [${citationNum}] from ${source.source}`}
              >
                [{citationNum}]
              </button>
            );
          })}
        </Fragment>
      );
    });
  }

  const scopeHint =
    readyCount === 0
      ? "No ready documents yet"
      : selectedCount === readyCount
        ? `Searching all ${readyCount} ready files`
        : `Scoped to ${selectedCount} of ${readyCount} files`;

  return (
    <main className="chat-panel" aria-label="Question and answer chat">
      <header className="chat-header">
        <div>
          <h1>Ask Your Notes</h1>
          <p className="muted-text">
            {scopeHint}. Click citation chips like <code>[1]</code> to inspect
            source passages.
          </p>
        </div>
        <div className="header-right">
          <label className="user-selector" title="Active user for retrieval access control">
            <span>User:</span>
            <select
              value={userId}
              onChange={(e) => onUserIdChange(e.target.value)}
              aria-label="Active user profile"
            >
              <option value="default_user">default_user</option>
              <option value="alice">alice</option>
              <option value="bob">bob</option>
            </select>
          </label>
          <span
            className={`backend-pill ${backendOnline ? "is-online" : "is-offline"}`}
            title={
              backendOnline && healthInfo
                ? `Connected (${healthInfo.readyDocuments} docs, ${healthInfo.chunks} passages, encryption: ${healthInfo.encryptionAtRest ? "on" : "off"}, PII mask: ${healthInfo.piiMasking ? "on" : "off"})`
                : `Cannot reach ${RAG_API_CONFIG.baseUrl}`
            }
          >
            <span
              className={`health-dot ${backendOnline ? "online" : "offline"}`}
              aria-hidden="true"
            />
            <span>{backendOnline ? "Connected" : "Offline"}</span>
            <span className="api-url-text">· {RAG_API_CONFIG.baseUrl}</span>
          </span>
          {messages.length > 0 && (
            <button
              type="button"
              className="secondary-button"
              onClick={() => {
                setActivePassage(null);
                onClearChat();
              }}
              disabled={isAnswering}
            >
              Clear Chat
            </button>
          )}
        </div>
      </header>

      {!backendOnline && (
        <div className="offline-banner" role="alert">
          Backend at <strong>{RAG_API_CONFIG.baseUrl}</strong> is currently
          offline. Run <code>./start.ps1</code> or{" "}
          <code>python backend/server.py</code> to connect.
        </div>
      )}

      <div className={`chat-workspace ${activePassage ? "with-drawer" : ""}`}>
        <div className="chat-main-column">
          <div className="chat-thread" aria-live="polite">
            {messages.length === 0 ? (
              <div className="chat-empty-state">
                <h2>Ready when you are</h2>
                <p className="muted-text">
                  {readyCount > 0
                    ? "Ask a question below or pick one of the one-click study tools."
                    : "Upload a PDF, Markdown, or text file on the left to begin."}
                </p>
                <div className="starter-chips">
                  {[
                    "Summarize the main points of the selected notes.",
                    "What key terms or definitions are covered?",
                  ].map((sample) => (
                    <button
                      key={sample}
                      type="button"
                      className="chip-button"
                      onClick={() => {
                        setInputError(null);
                        setQuestion(sample);
                      }}
                    >
                      {sample}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((msg) => (
                <div
                  key={msg.id}
                  className={`message-row ${
                    msg.role === "user" ? "message-user" : "message-assistant"
                  }`}
                >
                  <div className="message-bubble">
                    <div className="message-header-row">
                      <span className="message-author">
                        {msg.role === "user" ? "You" : "Assistant"}
                      </span>
                      {msg.role === "assistant" && !msg.errorMessage && (
                        <button
                          type="button"
                          className="copy-button"
                          onClick={() => handleCopyAnswer(msg.id, msg.content)}
                        >
                          {copiedId === msg.id ? "Copied!" : "Copy Answer"}
                        </button>
                      )}
                    </div>

                    {msg.errorMessage ? (
                      <div className="chat-error-card" role="alert">
                        <p>{msg.errorMessage}</p>
                        {msg.retryQuestion && (
                          <button
                            type="button"
                            className="secondary-button retry-button"
                            onClick={() => onAskQuestion(msg.retryQuestion!)}
                            disabled={isAnswering}
                          >
                            Try again
                          </button>
                        )}
                      </div>
                    ) : (
                      <div className="message-text">
                        {msg.role === "assistant"
                          ? renderCitedText(msg)
                          : msg.content}
                      </div>
                    )}

                    {msg.flashcards && msg.flashcards.length > 0 && (
                      <div className="flashcards-grid" aria-label="Generated flashcards">
                        {msg.flashcards.map((card, idx) => {
                          const key = `${msg.id}-card-${idx}`;
                          const revealed = revealedCards.has(key);
                          return (
                            <div key={key} className="flashcard">
                              <div className="flashcard-q">
                                <strong>Q{idx + 1}:</strong> {card.question}
                              </div>
                              {revealed ? (
                                <div className="flashcard-a">
                                  <strong>A:</strong> {card.answer}
                                  {card.source && (
                                    <div className="flashcard-src">
                                      Source: {card.source}
                                      {card.page !== null ? ` (p.${card.page})` : ""}
                                    </div>
                                  )}
                                </div>
                              ) : null}
                              <button
                                type="button"
                                className="link-button"
                                onClick={() => toggleCardReveal(key)}
                              >
                                {revealed ? "Hide answer" : "Show answer"}
                              </button>
                            </div>
                          );
                        })}
                      </div>
                    )}

                    {msg.role === "assistant" &&
                      !msg.errorMessage &&
                      msg.sources !== undefined && (
                        <section
                          className="sources-section"
                          aria-label="Source references"
                        >
                          <div className="sources-title">
                            Sources checked ({msg.sources.length})
                          </div>
                          {msg.sources.length === 0 ? (
                            <p className="muted-text no-sources-note">
                              No matching passages met the threshold in the
                              selected documents.
                            </p>
                          ) : (
                            <div className="source-pill-row">
                              {msg.sources.map((src) => {
                                const isSelected =
                                  activePassage?.messageId === msg.id &&
                                  activePassage.source.citationId ===
                                    src.citationId;
                                return (
                                  <button
                                    key={`${msg.id}-src-${src.citationId}`}
                                    type="button"
                                    className={`source-ref-button ${
                                      isSelected ? "is-active" : ""
                                    }`}
                                    onClick={() =>
                                      setActivePassage({
                                        messageId: msg.id,
                                        source: src,
                                      })
                                    }
                                  >
                                    <span className="ref-num">
                                      [{src.citationId}]
                                    </span>
                                    <span className="ref-file">{src.source}</span>
                                    <span className="ref-meta">
                                      {src.page !== null
                                        ? `p.${src.page}`
                                        : "doc"}
                                      {src.score !== null
                                        ? ` · ${formatScore(src.score)}`
                                        : ""}
                                    </span>
                                  </button>
                                );
                              })}
                            </div>
                          )}
                        </section>
                      )}
                  </div>
                </div>
              ))
            )}

            {isAnswering && (
              <div className="message-row message-assistant">
                <div className="message-bubble loading-bubble" role="status">
                  <div className="message-author">Assistant</div>
                  <div className="loading-indicator">
                    <span className="spinner-dot" aria-hidden="true" />
                    <span>Searching documents and generating an answer…</span>
                  </div>
                </div>
              </div>
            )}

            <div ref={threadEndRef} />
          </div>

          <form className="chat-composer" onSubmit={handleSubmit} noValidate>
            <div className="study-actions-bar" aria-label="Study actions">
              {PROMPT_STUDY_ACTIONS.map((action) => (
                <button
                  key={action.label}
                  type="button"
                  className="study-action-btn"
                  disabled={isAnswering || readyCount === 0}
                  onClick={() => submitQuestion(action.prompt)}
                >
                  {action.label}
                </button>
              ))}
              <button
                type="button"
                className="study-action-btn"
                disabled={isAnswering || readyCount === 0 || selectedCount === 0}
                onClick={onSummarizeSelected}
              >
                Summarize Selected
              </button>
              <button
                type="button"
                className="study-action-btn"
                disabled={isAnswering || readyCount === 0 || selectedCount === 0}
                onClick={onGenerateFlashcards}
              >
                Generate Flashcards
              </button>
            </div>

            {inputError && (
              <div className="composer-error" role="alert">
                {inputError}
              </div>
            )}

            <div className="composer-row">
              <textarea
                value={question}
                onChange={(e) => {
                  setQuestion(e.target.value);
                  if (inputError && e.target.value.trim()) {
                    setInputError(null);
                  }
                }}
                onKeyDown={handleKeyDown}
                placeholder="Ask a question about your notes… (Enter to send, Shift+Enter for new line)"
                rows={2}
                disabled={isAnswering}
                aria-label="Question input"
              />
              <button
                type="submit"
                className="primary-button send-button"
                disabled={isAnswering}
              >
                {isAnswering ? "Answering…" : "Ask"}
              </button>
            </div>
          </form>
        </div>

        {activePassage && (
          <aside className="passage-drawer" aria-label="Passage inspector">
            <div className="passage-drawer-header">
              <div>
                <span className="drawer-badge">
                  Passage [{activePassage.source.citationId}]
                </span>
                <h3>{activePassage.source.source}</h3>
              </div>
              <button
                type="button"
                className="alert-close"
                onClick={() => setActivePassage(null)}
                aria-label="Close passage drawer"
              >
                ×
              </button>
            </div>

            <div className="drawer-meta">
              <span className="meta-pill">
                {activePassage.source.page !== null
                  ? `Page ${activePassage.source.page}`
                  : "Full document"}
              </span>
              {activePassage.source.chunkIndex !== null && (
                <span className="meta-pill">
                  Chunk #{activePassage.source.chunkIndex}
                </span>
              )}
              {activePassage.source.score !== null && (
                <span className="meta-pill score-pill">
                  {formatScore(activePassage.source.score)}
                </span>
              )}
            </div>

            <div className="drawer-body">
              {activePassage.source.text || "No passage text available."}
            </div>
          </aside>
        )}
      </div>
    </main>
  );
}
