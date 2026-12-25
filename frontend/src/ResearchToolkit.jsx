import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  ArrowLeft,
  BookOpen,
  Check,
  Clipboard,
  Download,
  FileText,
  FlaskConical,
  GraduationCap,
  Lightbulb,
  ListChecks,
  RefreshCw,
  ShieldAlert,
  Target,
} from "lucide-react";
import "./ResearchToolkit.css";

const API = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

const MODES = [
  { id: "summary", label: "Executive Summary", detail: "Problem, approach, results and conclusion.", icon: FileText },
  { id: "findings", label: "Key Findings", detail: "Extract the paper's main results and contributions.", icon: Target },
  { id: "methodology", label: "Methodology", detail: "Break down datasets, methods and evaluation.", icon: FlaskConical },
  { id: "limitations", label: "Limitations Review", detail: "Separate author-stated and inferred limitations.", icon: ShieldAlert },
  { id: "research_gaps", label: "Research Gaps", detail: "Find open questions and possible next steps.", icon: Lightbulb },
  { id: "glossary", label: "Concept Glossary", detail: "Explain technical terms in simple language.", icon: BookOpen },
  { id: "flashcards", label: "Study Flashcards", detail: "Generate question-and-answer revision cards.", icon: GraduationCap },
];

export default function ResearchToolkit({ document, onBack }) {
  const [activeMode, setActiveMode] = useState("summary");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [copied, setCopied] = useState(false);

  const activeTool = MODES.find((mode) => mode.id === activeMode) || MODES[0];

  async function generateInsight(mode = activeMode) {
    if (!document?.id || loading) return;

    setActiveMode(mode);
    setLoading(true);
    setError("");
    setResult(null);
    setCopied(false);

    try {
      const response = await fetch(API + "/documents/insights", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          document_id: document.id,
          mode,
          top_k: 12,
        }),
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Could not generate this research insight.");
      }
      setResult(data);
    } catch (requestError) {
      setError(requestError.message || "Something went wrong. Please try again.");
    } finally {
      setLoading(false);
    }
  }

  async function copyResult() {
    if (!result?.insight) return;
    try {
      await navigator.clipboard.writeText(result.insight);
      setCopied(true);
    } catch {
      setError("Clipboard access is unavailable in this browser.");
    }
  }

  function downloadResult() {
    if (!result?.insight) return;
    const evidence = (result.citations || [])
      .map((item) => "- " + item.source + ", page " + item.page)
      .join("\n");
    const markdown = "# " + result.title + "\n\n" + result.insight
      + "\n\n## Retrieved evidence\n\n" + evidence
      + "\n\n> " + (result.disclaimer || "") + "\n";
    const blob = new Blob([markdown], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = window.document.createElement("a");
    anchor.href = url;
    const safeName = (document?.filename || "research-paper").replace(/[^a-z0-9]+/gi, "-").toLowerCase();
    anchor.download = "aura-" + activeMode + "-" + safeName + ".md";
    anchor.click();
    URL.revokeObjectURL(url);
  }

  return (
    <section className="research-studio">
      <div className="studio-heading">
        <div>
          <span className="studio-eyebrow">AURA LABS / RESEARCH INTELLIGENCE</span>
          <h1>Research Studio</h1>
          <p>Turn a research PDF into structured insights, study material and evidence-backed notes.</p>
        </div>
        <div className="studio-mark"><BookOpen size={25} /></div>
      </div>

      {document?.id ? (
        <>
          <div className="studio-document">
            <div className="studio-document-icon"><FileText size={19} /></div>
            <div className="studio-document-meta">
              <strong>{document.filename}</strong>
              <span>{document.pages ? document.pages + " pages" : "Indexed PDF"} · Ready for analysis</span>
            </div>
            <span className="studio-ready"><Check size={13} /> Indexed</span>
          </div>

          <div className="studio-section-title">
            <div>
              <h2>Choose a research tool</h2>
              <p>Each result is generated from retrieved passages in this PDF.</p>
            </div>
            <span className="studio-count">7 TOOLS</span>
          </div>

          <div className="studio-tools">
            {MODES.map((mode) => {
              const Icon = mode.icon;
              return (
                <button
                  type="button"
                  key={mode.id}
                  className={"studio-tool " + (activeMode === mode.id ? "selected" : "")}
                  onClick={() => generateInsight(mode.id)}
                  disabled={loading}
                >
                  <span className="studio-tool-icon"><Icon size={18} /></span>
                  <span className="studio-tool-copy">
                    <strong>{mode.label}</strong>
                    <small>{mode.detail}</small>
                  </span>
                </button>
              );
            })}
          </div>

          {loading && (
            <div className="studio-loading">
              <RefreshCw size={18} className="spin" />
              <div><strong>Building your {activeTool.label.toLowerCase()}...</strong><span>AURA is retrieving relevant PDF evidence and analysing it.</span></div>
            </div>
          )}

          {error && <div className="studio-error">{error}</div>}

          {result && !loading && (
            <article className="studio-result">
              <div className="studio-result-heading">
                <div><span className="studio-eyebrow">GENERATED FROM YOUR PDF</span><h2>{result.title}</h2></div>
                <div className="studio-result-actions">
                  <button type="button" onClick={copyResult} title="Copy insight"><Clipboard size={15} /> {copied ? "Copied" : "Copy"}</button>
                  <button type="button" onClick={downloadResult} title="Download Markdown"><Download size={15} /> Export</button>
                  <button type="button" onClick={() => generateInsight(activeMode)} disabled={loading} title="Regenerate"><RefreshCw size={15} /></button>
                </div>
              </div>
              <div className="studio-markdown">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>{result.insight}</ReactMarkdown>
              </div>
              <div className="studio-evidence">
                <div><ListChecks size={16} /><strong>Evidence retrieved</strong><span>{result.retrieved_chunk_count} passages</span></div>
                <div className="studio-citations">
                  {(result.citations || []).map((citation) => (
                    <span key={citation.chunk_id}>{citation.source} · p. {citation.page}</span>
                  ))}
                </div>
                <p>{result.disclaimer}</p>
              </div>
            </article>
          )}

          {!result && !loading && !error && (
            <div className="studio-empty">
              <GraduationCap size={24} />
              <strong>Your research workspace is ready.</strong>
              <span>Choose any tool above to create a grounded analysis of the selected PDF.</span>
            </div>
          )}
        </>
      ) : (
        <div className="studio-no-document">
          <FileText size={30} />
          <h2>No PDF selected</h2>
          <p>Upload a research PDF in a new chat, or open a previous chat that already has a PDF attached. Then return here to generate research insights.</p>
          <button type="button" onClick={onBack}><ArrowLeft size={16} /> Back to chat</button>
        </div>
      )}
    </section>
  );
}
