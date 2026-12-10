import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity, AlertTriangle, Camera, CheckCircle2, Download, Image as ImageIcon,
  Info, MessageSquare, Send, ShieldCheck, Stethoscope, UploadCloud, X
} from "lucide-react";
import "./styles.css";

const API_BASE = import.meta.env.VITE_API_BASE_URL || (window.location.port === "5173" ? "http://localhost:5000" : "");

const TARGET_CONDITIONS = new Set([
  "amalgam filling",
  "calculus",
  "fixed prosthesis",
  "incisive papilla",
  "non-carious lesion",
  "palatine raphe",
  "staining or visible changes without cavitation",
  "temporary restoration",
  "tongue",
  "tooth coloured filling",
  "visible changes with cavitation",
  "visible changes with microcavitation",
]);

function getDisplayedToothAnalysis(items = []) {
  const matched = items.filter((item) =>
    TARGET_CONDITIONS.has((item?.condition || "").trim().toLowerCase())
  );
  if (matched.length > 0) return matched;
  return [{
    tooth_id: 1,
    condition: "Healthy",
    explanation: "None of the listed dental conditions were detected.",
    confidence: 1,
    recommended_action: "Continue regular oral hygiene and routine dental checkups.",
  }];
}

async function loadImageForPdf(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("Unable to fetch annotated image.");
  const blob = await response.blob();
  const dataUrl = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("Failed to read annotated image."));
    reader.readAsDataURL(blob);
  });
  const dimensions = await new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve({ width: img.naturalWidth || 800, height: img.naturalHeight || 600 });
    img.onerror = () => reject(new Error("Failed to decode annotated image."));
    img.src = dataUrl;
  });
  return { dataUrl, ...dimensions };
}

function Metric({ icon, label, value, tone }) {
  return (
    <div className={`metric ${tone || ""}`}>
      <div className="metric-icon">{icon}</div>
      <div><span>{label}</span><strong>{value}</strong></div>
    </div>
  );
}

function App() {
  const inputRef = useRef(null);
  const videoRef = useRef(null);
  const cameraStreamRef = useRef(null);
  const chatEndRef = useRef(null);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [symptoms, setSymptoms] = useState("");
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [cameraActive, setCameraActive] = useState(false);
  const [chatMessages, setChatMessages] = useState([]);
  const [chatInput, setChatInput] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const [chatError, setChatError] = useState("");
  const [activeTab, setActiveTab] = useState("analysis");

  useEffect(() => {
    if (cameraActive && videoRef.current && cameraStreamRef.current) {
      videoRef.current.srcObject = cameraStreamRef.current;
    }
  }, [cameraActive]);

  useEffect(() => () => {
    cameraStreamRef.current?.getTracks().forEach((track) => track.stop());
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [chatMessages, chatLoading]);

  const selectFile = (selected) => {
    if (!selected) return;
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResult(null);
    setError("");
    setChatMessages([]);
    setChatInput("");
    setChatError("");
  };

  const startCamera = async () => {
    setError("");
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Camera access requires HTTPS or localhost and a supported browser.");
      }
      cameraStreamRef.current = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
        audio: false
      });
      setCameraActive(true);
    } catch (err) {
      setError(err.name === "NotAllowedError"
        ? "Camera permission was denied. Allow camera access in your browser settings."
        : err.message || "Unable to access the camera.");
    }
  };

  const stopCamera = () => {
    cameraStreamRef.current?.getTracks().forEach((track) => track.stop());
    cameraStreamRef.current = null;
    setCameraActive(false);
  };

  const captureImage = () => {
    const video = videoRef.current;
    if (!video || !video.videoWidth) {
      setError("Camera is not ready yet. Please wait a moment and try again.");
      return;
    }
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    canvas.toBlob((blob) => {
      if (blob) selectFile(new File([blob], `dental-capture-${Date.now()}.jpg`, { type: "image/jpeg" }));
      stopCamera();
    }, "image/jpeg", 0.92);
  };

  const analyze = async () => {
    if (!file) {
      setError("Please select a dental image first.");
      return;
    }
    setError("");
    setProgress(12);
    const form = new FormData();
    form.append("image", file);
    form.append("symptoms", symptoms);
    try {
      const timer = setInterval(() => setProgress((value) => Math.min(value + 8, 88)), 350);
      const response = await fetch(`${API_BASE}/api/analyze`, { method: "POST", body: form });
      clearInterval(timer);
      const data = await response.json();
      if (!response.ok) throw new Error(data.details || data.error || "Analysis failed.");
      setProgress(100);
      setResult(data);
      const findings = getDisplayedToothAnalysis(data.assessment?.tooth_analysis);
      const summaryText = findings.length === 1 && findings[0].condition === "Healthy"
        ? "Your screening is complete and no targeted abnormalities were detected. Ask me any follow-up questions about your results or oral care."
        : `Your screening is complete with ${findings.length} finding(s) (${findings.map((f) => `#${f.tooth_id} ${f.condition}`).join(", ")}). Ask me about any prediction number or next steps.`;
      setChatMessages([{
        role: "assistant",
        content: summaryText,
        provider: data.assessment?.llm_provider || "AI Dentist Assistant"
      }]);
      setChatError("");
    } catch (err) {
      setError(err.message);
      setProgress(0);
    }
  };

  const sendChatMessage = async (presetText) => {
    const text = (typeof presetText === "string" ? presetText : chatInput).trim();
    if (!text || !result || chatLoading) return;

    const history = chatMessages.map(({ role, content }) => ({ role, content }));
    const nextMessages = [...chatMessages, { role: "user", content: text }];
    setChatMessages(nextMessages);
    if (typeof presetText !== "string") setChatInput("");
    setChatError("");
    setChatLoading(true);

    try {
      const response = await fetch(`${API_BASE}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          analysis_id: result.analysis_id,
          message: text,
          history
        })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Unable to get a response.");
      setChatMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: data.reply,
          provider: data.llm_provider || (data.llm_status === "generated" ? "Gemini (Google GenAI)" : "Rule-based dental assistant")
        }
      ]);
    } catch (err) {
      setChatError(err.message);
    } finally {
      setChatLoading(false);
    }
  };

  const downloadReport = async () => {
    if (!result) return;
    const { jsPDF } = await import("jspdf");
    const assessment = result.assessment;
    const toothItems = getDisplayedToothAnalysis(assessment.tooth_analysis);
    let annotatedImg = null;
    try {
      annotatedImg = await loadImageForPdf(`${API_BASE}${result.annotated_image}`);
    } catch {
      annotatedImg = null;
    }

    const pdf = new jsPDF();
    let y = 18;
    const writeLine = (line, isHeading = false, isTitle = false) => {
      if (y > 275) {
        pdf.addPage();
        y = 18;
      }
      if (isHeading) {
        y += isTitle ? 0 : 4;
        pdf.setFont("helvetica", "bold");
        pdf.setFontSize(isTitle ? 16 : 12);
      } else {
        pdf.setFont("helvetica", "normal");
        pdf.setFontSize(10);
      }
      const wrapped = pdf.splitTextToSize(line || " ", 176);
      pdf.text(wrapped, 17, y);
      y += wrapped.length * 5 + (isHeading ? 3 : 1);
    };

    writeLine("DENTAL AI SCREENING REPORT", true, true);
    writeLine(`Analysis ID: ${result.analysis_id}`);
    writeLine(`Analysis date: ${result.analysis_date}`);
    writeLine(`Overall assessment: ${assessment.overall_assessment}`);
    writeLine("");

    if (annotatedImg) {
      writeLine("YOLO ANNOTATED IMAGE", true);
      const maxWidth = 176;
      const maxHeight = 95;
      const ratio = Math.min(maxWidth / annotatedImg.width, maxHeight / annotatedImg.height);
      const drawWidth = annotatedImg.width * ratio;
      const drawHeight = annotatedImg.height * ratio;
      if (y + drawHeight > 275) {
        pdf.addPage();
        y = 18;
      }
      pdf.addImage(annotatedImg.dataUrl, "JPEG", 17, y, drawWidth, drawHeight);
      y += drawHeight + 6;
    }

    writeLine("DETECTION SUMMARY", true);
    writeLine(`Total detections: ${result.detection_summary.total_detections}`);
    writeLine(`Healthy detections: ${result.detection_summary.healthy_teeth}`);
    writeLine(`Other detections: ${result.detection_summary.abnormal_detections}`);
    writeLine("");

    writeLine("TOOTH ANALYSIS", true);
    toothItems.forEach((tooth) => {
      writeLine(`${tooth.tooth_id}. ${tooth.condition} (${Math.round(tooth.confidence * 100)}% confidence)\n   ${tooth.explanation}\n   ${tooth.recommended_action}`);
    });
    writeLine("");

    writeLine("DENTAL CARE PLAN", true);
    assessment.dental_care_plan.forEach((item) => writeLine(`- ${item}`));
    writeLine("");

    writeLine("CONSULTATION", true);
    writeLine(`${assessment.dentist_recommendation.urgency}: ${assessment.dentist_recommendation.reason}`);
    writeLine("");

    writeLine("LIMITATIONS", true);
    assessment.limitations.forEach((item) => writeLine(`- ${item}`));
    writeLine("");
    writeLine("This is an AI-assisted screening result, not a confirmed diagnosis. Consult a licensed dental professional for diagnosis and treatment.");

    pdf.save(`dental-report-${result.analysis_id}.pdf`);
  };

  const summary = result?.detection_summary;
  const assessment = result?.assessment;
  const recommendation = assessment?.dentist_recommendation;
  const displayedToothAnalysis = assessment ? getDisplayedToothAnalysis(assessment.tooth_analysis) : [];

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand"><div className="brand-mark"><ShieldCheck size={24} /></div><div><strong>DentaVision</strong><span>AI Health</span></div></div>
        <nav>
          <button
            type="button"
            className={activeTab === "analysis" ? "active" : ""}
            onClick={() => setActiveTab("analysis")}
          >
            <Activity size={19}/> Analysis
          </button>
          <button
            type="button"
            className={activeTab === "report" ? "active" : ""}
            onClick={() => setActiveTab("report")}
          >
            <Stethoscope size={19}/> Dental report
          </button>
        </nav>
        <div className="safety-card"><Info size={18}/><p>Educational screening only. This tool does not replace a licensed dental professional.</p></div>
      </aside>

      <main>
        <header>
          <div>
            <p className="eyebrow">Dental health dashboard</p>
            <h1>{activeTab === "report" ? "Dental Screening Report" : "AI Dental Analysis"}</h1>
          </div>
          {result && <button className="download" onClick={downloadReport}><Download size={17}/> Download report</button>}
        </header>

        {activeTab === "report" ? (
          <section className="report-page">
            {!result ? (
              <div className="empty-state">
                <div><Stethoscope size={32}/></div>
                <h2>No dental report yet</h2>
                <p>Upload and analyze a dental image first to view and download the full screening report.</p>
                <button type="button" className="report-back-btn" onClick={() => setActiveTab("analysis")}>
                  Go to Analysis
                </button>
              </div>
            ) : (
              <div className="report-sheet">
                <div className="report-sheet-head">
                  <div>
                    <p className="eyebrow">Screening summary</p>
                    <h2>{assessment.overall_assessment}</h2>
                    <small>Analysis ID: {result.analysis_id} · {new Date(result.analysis_date).toLocaleString()}</small>
                  </div>
                  <div className="report-actions">
                    <button type="button" className="camera-button" onClick={() => setActiveTab("analysis")}>Back to Analysis</button>
                    <button type="button" className="download" onClick={downloadReport}><Download size={17}/> Download PDF</button>
                  </div>
                </div>

                <div className="image-grid">
                  <figure><figcaption>Original image</figcaption><img src={`${API_BASE}${result.original_image}`} alt="Original dental" /></figure>
                  <figure><figcaption>YOLO annotated</figcaption><img src={`${API_BASE}${result.annotated_image}`} alt="Annotated dental" /></figure>
                </div>

                <div className="metrics">
                  <Metric icon={<ImageIcon size={20}/>} label="Detected objects" value={summary.total_detections} />
                  <Metric icon={<CheckCircle2 size={20}/>} label="Healthy detections" value={summary.healthy_teeth} tone="healthy" />
                  <Metric icon={<AlertTriangle size={20}/>} label="Needs assessment" value={summary.abnormal_detections} tone="warning" />
                </div>

                {recommendation && (
                  <div className={`recommendation ${recommendation.urgency === "Emergency" ? "urgent" : ""}`}>
                    <div className="recommendation-icon"><Stethoscope size={22}/></div>
                    <div><span>{recommendation.urgency}</span><strong>{recommendation.reason}</strong></div>
                  </div>
                )}

                <section className="analysis-card">
                  <h2>Tooth analysis</h2>
                  <div className="tooth-list">
                    {displayedToothAnalysis.map((tooth) => (
                      <article key={`report-${tooth.tooth_id}-${tooth.condition}`}>
                        <div className={`tooth-badge ${tooth.condition === "Healthy" ? "healthy" : ""}`}>{tooth.tooth_id}</div>
                        <div className="tooth-copy">
                          <div><strong>{tooth.condition}</strong><span>{Math.round(tooth.confidence * 100)}% confidence</span></div>
                          <p>{tooth.explanation}</p>
                          <small>{tooth.recommended_action}</small>
                        </div>
                      </article>
                    ))}
                  </div>
                </section>

                <section className="analysis-card">
                  <h2>Dental care plan</h2>
                  <ul className="care-plan">{assessment.dental_care_plan.map((item) => <li key={`plan-${item}`}><CheckCircle2 size={17}/>{item}</li>)}</ul>
                </section>

                <section className="analysis-card">
                  <h2>Limitations & disclaimer</h2>
                  <ul className="limitations-list">
                    {assessment.limitations.map((item) => <li key={`lim-${item}`}>{item}</li>)}
                  </ul>
                  <p className="report-disclaimer">This is an AI-assisted screening result, not a confirmed diagnosis. Consult a licensed dental professional for diagnosis and treatment.</p>
                </section>
              </div>
            )}
          </section>
        ) : (
        <section className="workspace">
          <div className="upload-column">
            <div
              className={`dropzone ${preview ? "has-preview" : ""}`}
              onDragOver={(event) => event.preventDefault()}
              onDrop={(event) => { event.preventDefault(); selectFile(event.dataTransfer.files[0]); }}
              onClick={() => inputRef.current?.click()}
            >
              {preview ? (
                <img src={preview} alt="Uploaded dental image" />
              ) : (
                <div className="drop-content"><div className="upload-icon"><UploadCloud size={28}/></div><strong>Upload dental image</strong><span>Drag & drop or click to browse</span><small>PNG, JPG, JPEG or WEBP · max 15 MB</small></div>
              )}
              <input ref={inputRef} type="file" accept=".png,.jpg,.jpeg,.webp" onChange={(event) => selectFile(event.target.files[0])} />
            </div>
            <div className="camera-controls">
              {!cameraActive ? (
                <button className="camera-button" onClick={startCamera}><Camera size={17}/> Capture with camera</button>
              ) : (
                <div className="camera-panel">
                  <video ref={videoRef} autoPlay playsInline muted aria-label="Live dental image camera preview" />
                  <div className="camera-actions">
                    <button className="camera-button" onClick={captureImage}><Camera size={17}/> Capture image</button>
                    <button className="camera-close" onClick={stopCamera} aria-label="Close camera"><X size={18}/></button>
                  </div>
                </div>
              )}
            </div>

            <label className="symptoms">
              <span>Reported symptoms <em>optional</em></span>
              <textarea value={symptoms} onChange={(event) => setSymptoms(event.target.value)} placeholder="For example: sensitivity, swelling, or pain..." />
            </label>
            {progress > 0 && progress < 100 && <div className="progress"><div style={{ width: `${progress}%` }} /></div>}
            {error && <div className="error"><AlertTriangle size={17}/>{error}</div>}
            <button className="analyze" disabled={!file || (progress > 0 && progress < 100)} onClick={analyze}>
              {progress > 0 && progress < 100 ? "Analyzing image..." : "Analyze dental image"}
            </button>
          </div>

          <div className="results-column">
            {!result ? (
              <div className="empty-state"><div><ImageIcon size={32}/></div><h2>Ready for assessment</h2><p>Upload a clear dental image to review detections and generate a patient-friendly report.</p></div>
            ) : (
              <>
                <div className="image-grid">
                  <figure><figcaption>Original image</figcaption><img src={`${API_BASE}${result.original_image}`} alt="Original dental" /></figure>
                  <figure><figcaption>YOLO annotated</figcaption><img src={`${API_BASE}${result.annotated_image}`} alt="Annotated dental" /></figure>
                </div>

                <div className="metrics">
                  <Metric icon={<ImageIcon size={20}/>} label="Detected objects" value={summary.total_detections} />
                  <Metric icon={<CheckCircle2 size={20}/>} label="Healthy detections" value={summary.healthy_teeth} tone="healthy" />
                  <Metric icon={<AlertTriangle size={20}/>} label="Needs assessment" value={summary.abnormal_detections} tone="warning" />
                </div>

                <div className={`llm-status ${assessment.llm_status === "generated" ? "llm-active" : "llm-fallback"}`}>
                  <strong>{assessment.llm_status === "generated"
                    ? `LLM assessment · ${assessment.llm_provider || "Gemini"}`
                    : "Rule-based fallback · no LLM assessment generated"}</strong>
                  {assessment.llm_error && <span>{assessment.llm_error} Configure GEMINI_API_KEY in the backend `.env` (or environment) and restart Flask.</span>}
                </div>

                {recommendation && <div className={`recommendation ${recommendation.urgency === "Emergency" ? "urgent" : ""}`}><div className="recommendation-icon"><Stethoscope size={22}/></div><div><span>{recommendation.urgency}</span><strong>{recommendation.reason}</strong></div></div>}

                <section className="analysis-card">
                  <h2>Tooth analysis</h2>
                  <div className="tooth-list">
                    {displayedToothAnalysis.map((tooth) => (
                      <article key={`${tooth.tooth_id}-${tooth.condition}`}>
                        <div className={`tooth-badge ${tooth.condition === "Healthy" ? "healthy" : ""}`}>{tooth.tooth_id}</div>
                        <div className="tooth-copy"><div><strong>{tooth.condition}</strong><span>{Math.round(tooth.confidence * 100)}% confidence</span></div><p>{tooth.explanation}</p><small>{tooth.recommended_action}</small></div>
                      </article>
                    ))}
                  </div>
                </section>

                <section className="analysis-card">
                  <h2>Dental care plan</h2>
                  <ul className="care-plan">{assessment.dental_care_plan.map((item) => <li key={item}><CheckCircle2 size={17}/>{item}</li>)}</ul>
                </section>

                <section className="analysis-card chat-card">
                  <div className="chat-header">
                    <h2><MessageSquare size={17}/> Chat with AI Dentist</h2>
                    <span>Ask about prediction numbers or next steps</span>
                  </div>
                  <div className="chat-suggestions">
                    <button type="button" onClick={() => sendChatMessage("Explain the detected findings in simple terms.")}>Explain my findings</button>
                    <button type="button" onClick={() => sendChatMessage("How soon should I visit a dentist?")}>Dentist urgency</button>
                    <button type="button" onClick={() => sendChatMessage("What oral care steps should I follow?")}>Daily care tips</button>
                  </div>
                  <div className="chat-messages">
                    {chatMessages.map((msg, idx) => (
                      <div key={idx} className={`chat-bubble ${msg.role}`}>
                        <p>{msg.content}</p>
                        {msg.provider && <small>{msg.provider}</small>}
                      </div>
                    ))}
                    {chatLoading && <div className="chat-bubble assistant"><p>Thinking...</p></div>}
                    <div ref={chatEndRef} />
                  </div>
                  {chatError && <div className="error"><AlertTriangle size={16}/>{chatError}</div>}
                  <form
                    className="chat-form"
                    onSubmit={(event) => {
                      event.preventDefault();
                      sendChatMessage();
                    }}
                  >
                    <input
                      type="text"
                      value={chatInput}
                      onChange={(event) => setChatInput(event.target.value)}
                      placeholder="Ask about prediction #3, symptoms, or oral care..."
                      disabled={chatLoading}
                    />
                    <button type="submit" disabled={!chatInput.trim() || chatLoading}>
                      <Send size={16}/> Send
                    </button>
                  </form>
                </section>
              </>
            )}
          </div>
        </section>
        )}
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
