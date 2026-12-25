import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Bot,
  Send,
  Plus,
  MessageSquare,
  Sparkles,
  Menu,
  User,
  X,
  Paperclip,
  BarChart3,
  Activity,
  RefreshCw,
  ShieldCheck,
  AlertTriangle,
  CheckCircle2,
  FileText,
} from "lucide-react";

import ResearchToolkit from "./ResearchToolkit";
import "./App.css";

const STORAGE_KEY = "aura_chat_history";
const API = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

function createId() {
  return crypto.randomUUID();
}

function App() {
  const [chats, setChats] = useState(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
      return Array.isArray(saved) ? saved : [];
    } catch {
      return [];
    }
  });

  const [activeChatId, setActiveChatId] = useState(null);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState("");
  const [selectedDocument, setSelectedDocument] = useState(null);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [dashboardOpen, setDashboardOpen] = useState(false);
  const [verificationOpen, setVerificationOpen] = useState(false);
  const [researchStudioOpen, setResearchStudioOpen] = useState(false);
  const [verifyDocumentId, setVerifyDocumentId] = useState("");
  const [verifyQuestion, setVerifyQuestion] = useState("What architecture does the paper use?");
  const [verifyAnswer, setVerifyAnswer] = useState("");
  const [verifyTopK, setVerifyTopK] = useState(8);
  const [verificationResult, setVerificationResult] = useState(null);
  const [verificationLoading, setVerificationLoading] = useState(false);
  const [verificationError, setVerificationError] = useState("");
  const [evaluationInput, setEvaluationInput] = useState(JSON.stringify({
    k: 5,
    test_cases: [
      {
        question: "What are the major findings?",
        document_id: "345736a2-c12d-4696-9ab3-d57123f8955d",
        relevant_chunk_ids: ["d38178e3-6e85-4a1b-b77e-cd8249f8b54a"]
      },
      {
        question: "What methodology does the document use?",
        document_id: "345736a2-c12d-4696-9ab3-d57123f8955d",
        relevant_chunk_ids: ["b1801359-6b28-42bb-aca8-f0a7a9788d44"]
      }
    ]
  }, null, 2));
  const [evaluationResult, setEvaluationResult] = useState(null);
  const [evaluationLoading, setEvaluationLoading] = useState(false);
  const [evaluationError, setEvaluationError] = useState("");

  const bottomRef = useRef(null);
  const fileInputRef = useRef(null);

  const activeChat = chats.find(chat => chat.id === activeChatId);
  const messages = activeChat?.messages || [];

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(chats));
  }, [chats]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  function newChat() {
    if (loading || uploading) return;

    setDashboardOpen(false);
    setVerificationOpen(false);
    setResearchStudioOpen(false);
    setActiveChatId(null);
    setSelectedDocument(null);
    setInput("");
    setUploadStatus("");
  }

  function selectChat(id) {
    if (loading || uploading) return;

    setDashboardOpen(false);
    setVerificationOpen(false);
    setResearchStudioOpen(false);
    const chat = chats.find(item => item.id === id);
    setActiveChatId(id);
    setSelectedDocument(chat?.document || null);
    setUploadStatus("");
  }

  function deleteChat(id, event) {
    event.stopPropagation();
    if (loading || uploading) return;

    setChats(previous => previous.filter(chat => chat.id !== id));

    if (activeChatId === id) {
      setActiveChatId(null);
      setSelectedDocument(null);
    }
  }

  async function uploadPdf(event) {
    const file = event.target.files?.[0];
    if (!file) return;

    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setUploadStatus("Please select a PDF file.");
      event.target.value = "";
      return;
    }

    const MAX_PDF_SIZE = 50 * 1024 * 1024;
    if (file.size > MAX_PDF_SIZE) {
      setUploadStatus("PDF must be 50 MB or smaller. For larger files, split the PDF into smaller parts.");
      event.target.value = "";
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    setUploading(true);
    setUploadStatus(`Uploading ${file.name}...`);

    try {
      const response = await fetch(`${API}/documents/upload`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "PDF upload failed.");
      }

      const document = {
        id: data.document_id,
        filename: data.filename,
        pages: data.pages,
      };

      // Switching to a different PDF starts a fresh conversation.
      // This prevents answers from the previous PDF remaining in the
      // conversational context when the selected document changes.
      if (activeChat && activeChat.messages.length > 0) {
        setActiveChatId(null);
        setSelectedDocument(document);
        setUploadStatus(
          `${data.filename} indexed (${data.chunks} chunks). A fresh chat is ready for this PDF.`
        );
      } else {
        setSelectedDocument(document);
        setUploadStatus(
          `${data.filename} indexed successfully (${data.pages} pages, ${data.chunks} chunks).`
        );
      }
    } catch (error) {
      setUploadStatus(error.message);
    } finally {
      setUploading(false);
      event.target.value = "";
    }
  }

  function removeSelectedDocument() {
    if (loading || uploading) return;

    // Start a clean general conversation so previous PDF-derived answers
    // cannot be mistaken for answers from an unselected document.
    if (activeChat && activeChat.messages.length > 0) {
      setActiveChatId(null);
    }

    setSelectedDocument(null);
    setUploadStatus("PDF context removed. AURA will answer general questions.");
  }

  async function sendMessage(event) {
    event.preventDefault();

    const userMessage = input.trim();
    if (!userMessage || loading || uploading) return;

    const chatId = activeChatId || createId();
    const existingChat = chats.find(chat => chat.id === chatId);
    const documentForChat = selectedDocument || existingChat?.document || null;

    const history = [
      ...(existingChat?.messages || []),
      { role: "user", content: userMessage },
    ];

    const title = existingChat?.title ||
      (userMessage.length > 35
        ? userMessage.slice(0, 35) + "..."
        : userMessage);

    setActiveChatId(chatId);
    setInput("");
    setLoading(true);

    setChats(previous => {
      const updatedChat = {
        id: chatId,
        title,
        document: documentForChat,
        messages: [
          ...history,
          { role: "assistant", content: "" },
        ],
        updatedAt: Date.now(),
      };

      const exists = previous.some(chat => chat.id === chatId);

      return exists
        ? previous.map(chat => chat.id === chatId ? updatedChat : chat)
        : [updatedChat, ...previous];
    });

    try {
      const response = await fetch(`${API}/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: history,
          document_id: documentForChat?.id || null,
        }),
      });

      if (!response.ok) {
        let detail = "AI request failed.";
        try {
          const data = await response.json();
          detail = data.detail || detail;
        } catch {
          // Keep the generic message if the server did not return JSON.
        }
        throw new Error(detail);
      }

      if (!response.body) {
        throw new Error("Streaming is not supported by this response.");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let fullResponse = "";

      function updateAssistant(content) {
        setChats(previous => previous.map(chat =>
          chat.id === chatId
            ? {
                ...chat,
                document: documentForChat,
                messages: [
                  ...history,
                  { role: "assistant", content },
                ],
                updatedAt: Date.now(),
              }
            : chat
        ));
      }

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        fullResponse += decoder.decode(value, { stream: true });
        updateAssistant(fullResponse);
      }

      fullResponse += decoder.decode();

      if (!fullResponse.trim()) {
        throw new Error("AURA returned an empty response.");
      }

      updateAssistant(fullResponse);
    } catch (error) {
      setChats(previous => previous.map(chat =>
        chat.id === chatId
          ? {
              ...chat,
              document: documentForChat,
              messages: [
                ...history,
                { role: "assistant", content: `Error: ${error.message}` },
              ],
            }
          : chat
      ));
    } finally {
      setLoading(false);
    }
  }

  async function runEvaluation() {
    setEvaluationLoading(true);
    setEvaluationError("");
    setEvaluationResult(null);
    try {
      const payload = JSON.parse(evaluationInput);
      const response = await fetch(`${API}/rag/evaluate/compare`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "RAG evaluation failed.");
      setEvaluationResult(data);
    } catch (error) {
      setEvaluationError(error instanceof SyntaxError
        ? "Invalid JSON. Please check your test-case format."
        : error.message);
    } finally {
      setEvaluationLoading(false);
    }
  }

  async function runHallucinationCheck() {
    setVerificationLoading(true);
    setVerificationError("");
    setVerificationResult(null);
    try {
      const response = await fetch(`${API}/rag/verify`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          document_id: verifyDocumentId.trim(),
          question: verifyQuestion.trim(),
          answer: verifyAnswer.trim(),
          top_k: Number(verifyTopK),
        }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Verification failed.");
      setVerificationResult(data);
    } catch (error) {
      setVerificationError(error.message);
    } finally {
      setVerificationLoading(false);
    }
  }

  const sortedChats = [...chats].sort(
    (a, b) => (b.updatedAt || 0) - (a.updatedAt || 0)
  );

  return (
    <div className="app">
      {sidebarOpen && (
        <aside className="sidebar">
          <div className="brand">
            <div className="brand-icon"><Bot size={25} /></div>
            <h2>AURA</h2>
          </div>

          <button className="new-chat" onClick={newChat} disabled={loading || uploading}>
            <Plus size={19} />
            New Chat
          </button>

          <button
            className={`analytics-nav ${dashboardOpen ? "active" : ""}`}
            onClick={() => {
              setDashboardOpen(true);
              setVerificationOpen(false);
              setResearchStudioOpen(false);
              setActiveChatId(null);
              setSelectedDocument(null);
              setUploadStatus("");
            }}
          >
            <BarChart3 size={17} />
            RAG Analytics
          </button>

          <button
            className={`analytics-nav ${verificationOpen ? "active" : ""}`}
            onClick={() => {
              setDashboardOpen(false);
              setVerificationOpen(true);
              setResearchStudioOpen(false);
              setVerifyDocumentId(selectedDocument?.id || activeChat?.document?.id || verifyDocumentId);
              setVerificationResult(null);
              setVerificationError("");
              setUploadStatus("");
            }}
          >
            <ShieldCheck size={17} />
            Hallucination Check
          </button>

          <button
            className={"analytics-nav " + (researchStudioOpen ? "active" : "")}
            onClick={() => {
              setDashboardOpen(false);
              setVerificationOpen(false);
              setResearchStudioOpen(true);
              setUploadStatus("");
            }}
          >
            <Sparkles size={17} />
            Research Studio
          </button>

          <div className="sidebar-label">YOUR CHAT HISTORY</div>

          <div className="history-list">
            {sortedChats.length === 0 ? (
              <p className="empty-history">Your conversations will appear here.</p>
            ) : (
              sortedChats.map(chat => (
                <div
                  key={chat.id}
                  className={`history-item ${activeChatId === chat.id ? "active" : ""}`}
                  onClick={() => selectChat(chat.id)}
                  title={chat.title}
                >
                  <MessageSquare size={16} />
                  <span className="history-title">{chat.title}</span>
                  <button
                    className="delete-chat"
                    onClick={event => deleteChat(chat.id, event)}
                    title="Delete chat"
                    aria-label={`Delete ${chat.title}`}
                  >
                    <X size={15} />
                  </button>
                </div>
              ))
            )}
          </div>

          <div className="sidebar-bottom">
            <Sparkles size={17} />
            <span>Powered by Gemini AI</span>
          </div>
        </aside>
      )}

      <main className="main">
        <header className="topbar">
          <button className="icon-btn" onClick={() => setSidebarOpen(value => !value)}>
            <Menu size={21} />
          </button>
          <h3>{dashboardOpen ? "RAG Evaluation Dashboard" : verificationOpen ? "Hallucination Detection" : researchStudioOpen ? "Research Studio" : (activeChat?.title || "AURA Assistant")}</h3>
          <button className="icon-btn" onClick={newChat} disabled={loading || uploading} title="New Chat">
            <Plus size={20} />
          </button>
        </header>

        {dashboardOpen ? (
          <section className="rag-dashboard">
            <div className="dashboard-heading">
              <div>
                <span className="dashboard-eyebrow">AURA LABS / RETRIEVAL QUALITY</span>
                <h1>RAG Evaluation</h1>
                <p>Compare hybrid retrieval against hybrid + Cross-Encoder using the same labelled questions.</p>
              </div>
              <div className="dashboard-icon"><Activity size={24} /></div>
            </div>
            <div className="dashboard-info">
              <strong>Before you run:</strong> use manually verified relevant chunk IDs from
              <code> GET /rag/documents/&#123;document_id&#125;/chunks</code>. Both systems use identical test cases and labels.
            </div>
            <div className="evaluation-panel">
              <div className="panel-title">
                <div><h2>Evaluation test set</h2><p>Paste your document ID and relevant chunk IDs below.</p></div>
                <span className="method-pill">BASELINE vs RERANKED</span>
              </div>
              <textarea className="evaluation-json" value={evaluationInput}
                onChange={event => setEvaluationInput(event.target.value)} spellCheck="false" />
              {evaluationError && <div className="evaluation-error">{evaluationError}</div>}
              <div className="evaluation-actions">
                <span>Precision@K · Recall@K · MRR · NDCG@K</span>
                <button onClick={runEvaluation} disabled={evaluationLoading}>
                  {evaluationLoading ? <><RefreshCw size={16} className="spin" /> Running...</> : <><Activity size={16} /> Run comparison</>}
                </button>
              </div>
            </div>
            {evaluationResult && (
              <div className="evaluation-results">
                <div className="results-heading">
                  <div><h2>Performance comparison</h2><p>{evaluationResult.test_case_count} labelled questions · K = {evaluationResult.k}</p></div>
                  <span className="success-pill">Evaluation complete</span>
                </div>
                <div className="latency-grid">
                  <div className="metric-card"><span>Baseline latency</span><strong>{evaluationResult.latency_ms.baseline_average} ms</strong><small>Hybrid retrieval</small></div>
                  <div className="metric-card"><span>Reranked latency</span><strong>{evaluationResult.latency_ms.reranked_average} ms</strong><small>Includes Cross-Encoder</small></div>
                </div>
                <div className="comparison-table-wrap">
                  <table className="comparison-table">
                    <thead><tr><th>Metric</th><th>Baseline</th><th>Reranked</th><th>Change</th></tr></thead>
                    <tbody>
                      {Object.entries(evaluationResult.comparison).map(([key, value]) => (
                        <tr key={key}>
                          <td>{key.replaceAll("_", " ").toUpperCase()}</td>
                          <td>{Number(value.baseline).toFixed(4)}</td>
                          <td>{Number(value.reranked).toFixed(4)}</td>
                          <td className={value.delta > 0 ? "delta-positive" : value.delta < 0 ? "delta-negative" : ""}>{value.delta > 0 ? "+" : ""}{Number(value.delta).toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="system-results-grid">
                  <div className="system-result">
                    <h3>Baseline hybrid</h3><p>Gemini Vector + BM25 + RRF</p>
                    {Object.entries(evaluationResult.baseline.macro_average).filter(([key]) => ["precision_at_" + evaluationResult.k, "recall_at_" + evaluationResult.k, "mrr", "ndcg_at_" + evaluationResult.k].includes(key)).map(([key, value]) => <div className="system-metric" key={key}><span>{key.toUpperCase()}</span><strong>{Number(value).toFixed(4)}</strong></div>)}
                  </div>
                  <div className="system-result highlighted">
                    <h3>Cross-Encoder reranked</h3><p>Hybrid + local Cross-Encoder</p>
                    {Object.entries(evaluationResult.reranked.macro_average).filter(([key]) => ["precision_at_" + evaluationResult.k, "recall_at_" + evaluationResult.k, "mrr", "ndcg_at_" + evaluationResult.k].includes(key)).map(([key, value]) => <div className="system-metric" key={key}><span>{key.toUpperCase()}</span><strong>{Number(value).toFixed(4)}</strong></div>)}
                  </div>
                </div>
                <div className="query-breakdown">
                  <h2>Query-wise ranking</h2>
                  {evaluationResult.reranked.results.map((row, index) => <div className="query-row" key={index}><strong>{index + 1}. {row.question}</strong><span>Baseline MRR: {Number(evaluationResult.baseline.results[index]?.metrics?.mrr || 0).toFixed(4)}</span><span>Reranked MRR: {Number(row.metrics.mrr).toFixed(4)}</span></div>)}
                </div>
                <p className="evaluation-note">{evaluationResult.note}</p>
              </div>
            )}
          </section>
        ) : verificationOpen ? (
          <section className="rag-dashboard verification-dashboard">
            <div className="dashboard-heading">
              <div>
                <span className="dashboard-eyebrow">AURA LABS / ANSWER RELIABILITY</span>
                <h1>Hallucination Detection</h1>
                <p>Break an answer into factual claims and verify each claim against retrieved PDF evidence.</p>
              </div>
              <div className="dashboard-icon"><ShieldCheck size={24} /></div>
            </div>
            <div className="dashboard-info">
              <strong>Evidence-first verification:</strong> citations are checked against the exact retrieved chunk text.
              Claims without a valid quotation are downgraded to unsupported.
            </div>
            <div className="evaluation-panel">
              <div className="panel-title">
                <div><h2>Verification input</h2><p>Use the document ID returned when you uploaded the PDF.</p></div>
                <span className="method-pill">CLAIM-LEVEL CHECK</span>
              </div>
              <label className="verify-label">Document ID</label>
              <input className="verify-input" value={verifyDocumentId} onChange={event => setVerifyDocumentId(event.target.value)} placeholder="Paste document UUID" />
              <label className="verify-label">Question</label>
              <input className="verify-input" value={verifyQuestion} onChange={event => setVerifyQuestion(event.target.value)} placeholder="What do you want to verify?" />
              <label className="verify-label">Answer to verify</label>
              <textarea className="evaluation-json verify-answer" value={verifyAnswer} onChange={event => setVerifyAnswer(event.target.value)} placeholder="Paste AURA's generated answer here..." />
              <div className="verify-options">
                <label>Retrieved chunks</label>
                <select value={verifyTopK} onChange={event => setVerifyTopK(Number(event.target.value))}>
                  {[4, 6, 8, 10, 12, 16, 20].map(value => <option key={value} value={value}>{value}</option>)}
                </select>
              </div>
              {verificationError && <div className="evaluation-error">{verificationError}</div>}
              <div className="evaluation-actions">
                <span>Hybrid retrieval + Cross-Encoder + Gemini verification</span>
                <button onClick={runHallucinationCheck} disabled={verificationLoading || !verifyDocumentId.trim() || !verifyQuestion.trim() || !verifyAnswer.trim()}>
                  {verificationLoading ? <><RefreshCw size={16} className="spin" /> Verifying...</> : <><ShieldCheck size={16} /> Verify answer</>}
                </button>
              </div>
            </div>
            {verificationResult && (
              <div className="evaluation-results">
                <div className="results-heading">
                  <div><h2>Verification report</h2><p>{verificationResult.retrieved_chunk_count} evidence chunks · {verificationResult.verification_model}</p></div>
                  <span className="success-pill">Analysis complete</span>
                </div>
                <div className="verification-metrics">
                  <div className="metric-card"><span>Supported</span><strong>{verificationResult.claims.filter(claim => claim.status === "directly_supported").length}</strong><small>Direct PDF evidence</small></div>
                  <div className="metric-card"><span>Inferred</span><strong>{verificationResult.inferred_claim_count}</strong><small>Reasonable but indirect</small></div>
                  <div className="metric-card"><span>Unsupported</span><strong>{verificationResult.unsupported_claim_count}</strong><small>No validated support</small></div>
                </div>
                <div className="claim-list">
                  {(verificationResult.claims || []).map((claim, index) => (
                    <article className="claim-card" key={index}>
                      <div className="claim-heading">
                        <strong>Claim {index + 1}</strong>
                        <span className={`claim-status ${claim.status}`}>{claim.status.replaceAll("_", " ")}</span>
                      </div>
                      <p className="claim-text">{claim.claim}</p>
                      <p className="claim-explanation">{claim.explanation}</p>
                      <div className="claim-confidence">Evidence confidence estimate: {claim.confidence}%</div>
                      {(claim.evidence || []).map((citation, citationIndex) => (
                        <div className="verified-citation" key={citationIndex}>
                          <div><FileText size={14} /> <strong>{citation.source}</strong><span>Page {citation.page}</span></div>
                          <blockquote>{citation.excerpt}</blockquote>
                          <code>{citation.chunk_id}</code>
                        </div>
                      ))}
                      {claim.status === "unsupported" && <div className="unsupported-note"><AlertTriangle size={14} /> No validated evidence citation for this claim.</div>}
                    </article>
                  ))}
                </div>
                <div className="dashboard-info verification-summary"><strong>Overall assessment:</strong> {verificationResult.overall_assessment}</div>
                {verificationResult.citation_validation && (
                  <p className="evaluation-note">Citation validation: {verificationResult.citation_validation.validated_citation_count} exact matches · {verificationResult.citation_validation.invalid_citation_count} invalid citations rejected.</p>
                )}
                <p className="evaluation-note">{verificationResult.disclaimer}</p>
              </div>
            )}
          </section>
        ) : researchStudioOpen ? (
          <ResearchToolkit document={selectedDocument || activeChat?.document || null} onBack={() => setResearchStudioOpen(false)} />
        ) : (
        <section className="chat-area">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-icon"><Sparkles size={32} /></div>
              <h1>Meet AURA.</h1>
              <p>Your intelligent AI companion. Ask anything, explore everything.</p>
              <div className="suggestions">
                {[
                  "Explain Machine Learning",
                  "Write Python code",
                  "Explain System Design",
                  "Help me learn AI Agents",
                ].map((item, index) => (
                  <button key={index} onClick={() => setInput(item)}>{item}</button>
                ))}
              </div>
            </div>
          ) : (
            <div className="messages">
              {messages.map((message, index) => (
                <div
                  key={`${activeChatId}-${index}`}
                  className={`message-row ${message.role}`}
                >
                  <div className="avatar">
                    {message.role === "assistant" ? <Bot size={20} /> : <User size={19} />}
                  </div>

                  <div className="message-content markdown">
                    {message.role === "assistant" && !message.content ? (
                      <span className="typing">AURA is thinking...</span>
                    ) : (
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {message.content}
                      </ReactMarkdown>
                    )}
                  </div>
                </div>
              ))}
              <div ref={bottomRef} />
            </div>
          )}
        </section>
        )}

        <footer className="input-area" style={{ display: dashboardOpen || verificationOpen || researchStudioOpen ? "none" : undefined }}>
          {selectedDocument && (
            <div className="uploaded-file">
              <Paperclip size={16} />
              <span>
                {selectedDocument.filename}
                {selectedDocument.pages ? ` • ${selectedDocument.pages} pages` : ""}
              </span>
              <button
                type="button"
                onClick={removeSelectedDocument}
                disabled={loading || uploading}
                title="Remove selected PDF"
                aria-label="Remove selected PDF"
              >
                <X size={16} />
              </button>
            </div>
          )}

          {uploadStatus && <p className="upload-status">{uploadStatus}</p>}

          <form onSubmit={sendMessage} className="input-box">
            <button
              type="button"
              className="attach-btn"
              onClick={() => fileInputRef.current?.click()}
              disabled={uploading || loading}
              title="Upload PDF"
            >
              <Paperclip size={20} />
            </button>

            <input
              type="file"
              accept=".pdf,application/pdf"
              ref={fileInputRef}
              onChange={uploadPdf}
              hidden
            />

            <input
              value={input}
              onChange={event => setInput(event.target.value)}
              placeholder="Message AURA..."
              disabled={loading || uploading}
            />

            <button type="submit" disabled={!input.trim() || loading || uploading}>
              <Send size={20} />
            </button>
          </form>

          <p>AURA can make mistakes. Verify important information.</p>
        </footer>
      </main>
    </div>
  );
}

export default App;
