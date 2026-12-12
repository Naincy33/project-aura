
import { useState, useRef, useEffect } from "react";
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
const API = "http://127.0.0.1:8000";

function createId() {
  return crypto.randomUUID();
}

function App() {
  const [chats, setChats] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem(STORAGE_KEY)) || [];
    } catch {
      return [];
    }
  });

  const [activeChatId, setActiveChatId] = useState(null);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(true);

  const bottomRef = useRef(null);
  const fileInputRef = useRef(null);

  const activeChat = chats.find(
    (chat) => chat.id === activeChatId
  );

  const messages = activeChat?.messages || [];

  // Save chat history
  useEffect(() => {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify(chats)
    );
  }, [chats]);

  // Auto scroll
  useEffect(() => {
    bottomRef.current?.scrollIntoView({
      behavior: "smooth",
    });
  }, [messages]);

  // New chat
  const newChat = () => {
    if (loading) return;

    setActiveChatId(null);
    setInput("");
    setUploadStatus("");
  };

  // Open previous chat
  const selectChat = (id) => {
    if (loading) return;

    setActiveChatId(id);
    setUploadStatus("");
  };

  // Delete chat
  const deleteChat = (id, e) => {
    e.stopPropagation();

    if (loading) return;

    setChats((prev) =>
      prev.filter((chat) => chat.id !== id)
    );

    if (activeChatId === id) {
      setActiveChatId(null);
    }
  };

  // PDF Upload
  const uploadPdf = async (e) => {
    const file = e.target.files?.[0];

    if (!file) return;

    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setUploadStatus("Please select a PDF file.");
      e.target.value = "";
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setUploadStatus("PDF must be smaller than 10 MB.");
      e.target.value = "";
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    setUploading(true);
    setUploadStatus("Processing PDF...");

    try {
      const response = await fetch(
        `${API}/documents/upload`,
        {
          method: "POST",
          body: formData,
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "PDF upload failed"
        );
      }

      setUploadStatus(
        `${data.filename} uploaded successfully! ${data.chunks} chunks indexed.`
      );
    } catch (error) {
      setUploadStatus(error.message);
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  // Send message
  const sendMessage = async (e) => {
    e.preventDefault();

    const userMessage = input.trim();

    if (!userMessage || loading) return;

    const chatId = activeChatId || createId();

    const existingChat = chats.find(
      (chat) => chat.id === chatId
    );

    const history = [
      ...(existingChat?.messages || []),
      {
        role: "user",
        content: userMessage,
      },
    ];

    const title =
      existingChat?.title ||
      userMessage.slice(0, 35) +
        (userMessage.length > 35 ? "..." : "");

    setActiveChatId(chatId);
    setInput("");
    setLoading(true);

    // Create chat immediately
    setChats((prev) => {
      const exists = prev.some(
        (chat) => chat.id === chatId
      );

      const updatedChat = {
        id: chatId,
        title,
        messages: [
          ...history,
          {
            role: "assistant",
            content: "",
          },
        ],
        updatedAt: Date.now(),
      };

      if (exists) {
        return prev.map((chat) =>
          chat.id === chatId ? updatedChat : chat
        );
      }

      return [updatedChat, ...prev];
    });

    try {
      const response = await fetch(
        `${API}/chat/stream`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            messages: history,
          }),
        }
      );

      if (!response.ok) {
        let errorMessage = "Request failed";

        try {
          const data = await response.json();
          errorMessage = data.detail || errorMessage;
        } catch {}

        throw new Error(errorMessage);
      }

      if (!response.body) {
        throw new Error("Streaming unavailable");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();

      let fullResponse = "";

      const updateResponse = (content) => {
        setChats((prev) =>
          prev.map((chat) =>
            chat.id === chatId
              ? {
                  ...chat,
                  messages: [
                    ...history,
                    {
                      role: "assistant",
                      content,
                    },
                  ],
                  updatedAt: Date.now(),
                }
              : chat
          )
        );
      };

      while (true) {
        const { value, done } = await reader.read();

        if (done) break;

        fullResponse += decoder.decode(value, {
          stream: true,
        });

        updateResponse(fullResponse);
      }

      fullResponse += decoder.decode();

      if (!fullResponse.trim()) {
        throw new Error("Empty response from AURA");
      }

      updateResponse(fullResponse);

    } catch (error) {
      setChats((prev) =>
        prev.map((chat) =>
          chat.id === chatId
            ? {
                ...chat,
                messages: [
                  ...history,
                  {
                    role: "assistant",
                    content: `Error: ${error.message}`,
                  },
                ],
              }
            : chat
        )
      );
    } finally {
      setLoading(false);
    }
  };

  // Sort chats by latest activity
  const sortedChats = [...chats].sort(
    (a, b) =>
      (b.updatedAt || 0) - (a.updatedAt || 0)
  );

  return (
    <div className="app">

      {/* SIDEBAR */}
      {sidebarOpen && (
        <aside className="sidebar">

          <div className="brand">
            <div className="brand-icon">
              <Bot size={25} />
            </div>
            <h2>AURA</h2>
          </div>

          <button
            className="new-chat"
            onClick={newChat}
            disabled={loading}
          >
            <Plus size={19} />
            New Chat
          </button>

          <div className="sidebar-label">
            YOUR CHAT HISTORY
          </div>

          <div className="history-list">

            {sortedChats.length === 0 ? (
              <p className="empty-history">
                Your conversations will appear here.
              </p>
            ) : (
              sortedChats.map((chat) => (
                <div
                  key={chat.id}
                  className={`history-item ${
                    activeChatId === chat.id
                      ? "active"
                      : ""
                  }`}
                  onClick={() => selectChat(chat.id)}
                  title={chat.title}
                >
                  <MessageSquare size={16} />

                  <span className="history-title">
                    {chat.title}
                  </span>

                  <button
                    className="delete-chat"
                    onClick={(e) =>
                      deleteChat(chat.id, e)
                    }
                    title="Delete chat"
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

      {/* MAIN */}
      <main className="main">

        {/* HEADER */}
        <header className="topbar">

          <button
            className="icon-btn"
            onClick={() =>
              setSidebarOpen(!sidebarOpen)
            }
          >
            <Menu size={21} />
          </button>

          <h3>
            {activeChat?.title || "AURA Assistant"}
          </h3>

          <button
            className="icon-btn"
            onClick={newChat}
            disabled={loading}
            title="New Chat"
          >
            <Plus size={20} />
          </button>

        </header>

        {/* CHAT AREA */}
        <section className="chat-area">

          {messages.length === 0 ? (

            <div className="welcome">

              <div className="welcome-icon">
                <Sparkles size={32} />
              </div>

              <h1>Meet AURA.</h1>

              <p>
                Your intelligent AI companion.
                Ask anything, explore everything.
              </p>

              <div className="suggestions">
                {[
                  "Explain Machine Learning",
                  "Write Python code",
                  "Explain System Design",
                  "Help me learn AI Agents",
                ].map((item, i) => (
                  <button
                    key={i}
                    onClick={() => setInput(item)}
                  >
                    {item}
                  </button>
                ))}
              </div>

            </div>

          ) : (

            <div className="messages">

              {messages.map((msg, index) => (

                <div
                  key={`${activeChatId}-${index}`}
                  className={`message-row ${msg.role}`}
                >

                  <div className="avatar">
                    {msg.role === "assistant" ? (
                      <Bot size={20} />
                    ) : (
                      <User size={19} />
                    )}
                  </div>

                  <div className="message-content markdown">

                    {msg.role === "assistant" &&
                    !msg.content ? (

                      <span className="typing">
                        AURA is thinking...
                      </span>

                    ) : (

                      <ReactMarkdown
                        remarkPlugins={[remarkGfm]}
                      >
                        {msg.content}
                      </ReactMarkdown>

                    )}

                  </div>

                </div>

              ))}

              <div ref={bottomRef} />

            </div>

          )}

        </section>

        {/* INPUT AREA */}
        <footer className="input-area">

          {uploadStatus && (
            <p className="upload-status">
              {uploadStatus}
            </p>
          )}

          <form
            onSubmit={sendMessage}
            className="input-box"
          >

            {/* PDF ATTACHMENT */}
            <button
              type="button"
              className="attach-btn"
              onClick={() =>
                fileInputRef.current?.click()
              }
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

            {/* MESSAGE INPUT */}
            <input
              value={input}
              onChange={(e) =>
                setInput(e.target.value)
              }
              placeholder="Message AURA..."
              disabled={loading}
            />

            {/* SEND */}
            <button
              type="submit"
              disabled={!input.trim() || loading}
            >
              <Send size={20} />
            </button>

          </form>

          <p>
            AURA can make mistakes.
            Verify important information.
          </p>

        </footer>

      </main>

    </div>
  );
}

export default App;
