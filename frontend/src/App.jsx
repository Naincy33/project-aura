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
} from "lucide-react";

import "./App.css";

const STORAGE_KEY = "aura_chat_history";
const API = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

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

    setActiveChatId(null);
    setSelectedDocument(null);
    setInput("");
    setUploadStatus("");
  }

  function selectChat(id) {
    if (loading || uploading) return;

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

    if (file.size > 10 * 1024 * 1024) {
      setUploadStatus("PDF must be 10 MB or smaller.");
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
          <h3>{activeChat?.title || "AURA Assistant"}</h3>
          <button className="icon-btn" onClick={newChat} disabled={loading || uploading} title="New Chat">
            <Plus size={20} />
          </button>
        </header>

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

        <footer className="input-area">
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
