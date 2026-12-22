import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent, type DragEvent } from "react";

type AnalysisStatus = "queued" | "processing" | "completed" | "failed";
type IconName =
  | "activity" | "alert" | "audio" | "check" | "chevron" | "clock"
  | "file" | "history" | "home" | "info" | "layers" | "play"
  | "refresh" | "shield" | "trash" | "upload" | "video" | "x";

interface AnalysisSummary {
  id: string;
  original_name: string;
  status: AnalysisStatus;
  progress: number;
  created_at: string;
  updated_at: string;
  error?: string | null;
}

interface BranchReport {
  status: string;
  reason?: string;
  fake_probability?: number | null;
  interpretation?: string;
  faces_analyzed?: number;
  frames_analyzed?: number;
  segments_analyzed?: number;
  available_inputs?: number;
  findings?: Array<{ type: string; severity: string; detail: string }>;
  predictions?: Array<{
    timestamp_seconds: number;
    face_index: number;
    fake_probability: number;
  }>;
  model?: { validation_metrics?: Record<string, number> | null; checkpoint?: string };
}

interface AnalysisReport {
  analysis_id: string;
  overall_assessment: {
    status: string;
    fake_probability: number | null;
    risk_category: string | null;
    confidence: number | null;
    limitation: string;
  };
  video: {
    duration_seconds: number;
    width: number;
    height: number;
    frame_rate: number;
    video_codec: string;
    audio_available: boolean;
    audio_codec: string | null;
  };
  processing: {
    sampled_frame_count: number;
    faces_detected: number;
    audio_extracted: boolean;
    face_detector: string;
  };
  components: Record<string, BranchReport>;
  suspicious_segments: Array<{
    start_seconds: number;
    end_seconds: number;
    evidence: string;
    fake_probability: number;
  }>;
  review_notes: string[];
}

const BRANCHES: Array<{ key: string; title: string; description: string; icon: IconName }> = [
  { key: "spatial", title: "Visual clues", description: "Face detail and image artifacts", icon: "activity" },
  { key: "temporal", title: "Movement", description: "Consistency between frames", icon: "video" },
  { key: "audio", title: "Audio clues", description: "Signals in the sound", icon: "audio" },
  { key: "av_sync", title: "Audio–video match", description: "Sound and mouth movement", icon: "activity" },
  { key: "forensic", title: "File details", description: "Technical media observations", icon: "file" },
  { key: "fusion", title: "Overall prediction", description: "Combined model estimate", icon: "layers" },
];

const MAX_FILE_BYTES = 500_000_000;

function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
  const common = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    "aria-hidden": true as const,
  };

  switch (name) {
    case "activity":
      return <svg {...common}><path d="M3 12h4l3-8 4 16 3-8h4" /></svg>;
    case "alert":
      return <svg {...common}><path d="m10.3 3.9-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.7-3.1l-8-14a2 2 0 0 0-3.4 0Z" /><path d="M12 9v4m0 4h.01" /></svg>;
    case "audio":
      return <svg {...common}><path d="M9 18V5l12-2v13" /><circle cx="6" cy="18" r="3" /><circle cx="18" cy="16" r="3" /></svg>;
    case "check":
      return <svg {...common}><path d="m5 12 4 4L19 6" /></svg>;
    case "chevron":
      return <svg {...common}><path d="m9 18 6-6-6-6" /></svg>;
    case "clock":
      return <svg {...common}><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" /></svg>;
    case "file":
      return <svg {...common}><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" /><path d="M14 2v6h6M8 13h8m-8 4h8" /></svg>;
    case "history":
      return <svg {...common}><path d="M3 12a9 9 0 1 0 3-6.7L3 8" /><path d="M3 3v5h5m4-1v5l3 2" /></svg>;
    case "home":
      return <svg {...common}><path d="m3 10 9-7 9 7v10a1 1 0 0 1-1 1h-6v-7h-4v7H4a1 1 0 0 1-1-1Z" /></svg>;
    case "info":
      return <svg {...common}><circle cx="12" cy="12" r="9" /><path d="M12 11v5m0-8h.01" /></svg>;
    case "layers":
      return <svg {...common}><path d="m12 3 9 5-9 5-9-5 9-5Z" /><path d="m3 12 9 5 9-5M3 16l9 5 9-5" /></svg>;
    case "play":
      return <svg {...common}><path d="m8 5 12 7-12 7V5Z" /></svg>;
    case "refresh":
      return <svg {...common}><path d="M20 7v5h-5M4 17v-5h5" /><path d="M5.6 9A7 7 0 0 1 18 6l2 2M4 16l2 2a7 7 0 0 0 12.4-3" /></svg>;
    case "shield":
      return <svg {...common}><path d="M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11Z" /><path d="m9 12 2 2 4-4" /></svg>;
    case "trash":
      return <svg {...common}><path d="M3 6h18m-2 0-.9 14H5.9L5 6m4 0V4h6v2m-5 4v6m4-6v6" /></svg>;
    case "upload":
      return <svg {...common}><path d="M12 16V4m-5 5 5-5 5 5" /><path d="M4 16v4h16v-4" /></svg>;
    case "video":
      return <svg {...common}><rect x="3" y="5" width="13" height="14" rx="2" /><path d="m16 10 5-3v10l-5-3" /></svg>;
    case "x":
      return <svg {...common}><path d="m18 6-12 12M6 6l12 12" /></svg>;
  }
}

async function api<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    const body: unknown = await response.json().catch(() => null);
    const detail = typeof body === "object" && body !== null && "detail" in body
      ? String(body.detail)
      : `Request failed (${response.status}).`;
    throw new Error(detail);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

function prettyStatus(value: string) {
  return value.replace(/_/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function durationLabel(seconds: number) {
  const minutes = Math.floor(seconds / 60);
  const remainder = Math.floor(seconds % 60);
  return minutes ? `${minutes}:${String(remainder).padStart(2, "0")}` : `${remainder}s`;
}

function segmentTimeLabel(start: number, end: number) {
  const startLabel = durationLabel(start);
  const endLabel = durationLabel(end);
  return endLabel === startLabel ? `At ${startLabel}` : `${startLabel} – ${endLabel}`;
}

function dateLabel(value: string) {
  const date = new Date(value);
  return Number.isNaN(date.valueOf())
    ? "Just now"
    : date.toLocaleString(undefined, { month: "short", day: "numeric", year: "numeric", hour: "2-digit", minute: "2-digit" });
}

function scoreLabel(value?: number | null) {
  return typeof value === "number" && Number.isFinite(value)
    ? `${(value * 100).toFixed(1)}%`
    : "—";
}

function statusClass(value: string) {
  return `status-pill status-${value.replace(/[^a-z]/g, "-")}`;
}

function statusLabel(status: AnalysisStatus) {
  if (status === "completed") return "Complete";
  if (status === "failed") return "Failed";
  return status === "queued" ? "Queued" : "Processing";
}

export default function App() {
  const fileInput = useRef<HTMLInputElement>(null);
  const videoPlayer = useRef<HTMLVideoElement>(null);
  const [analyses, setAnalyses] = useState<AnalysisSummary[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [selected, setSelected] = useState<AnalysisSummary | null>(null);
  const [report, setReport] = useState<AnalysisReport | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(async () => {
    try {
      const history = await api<AnalysisSummary[]>("/api/analyses");
      setAnalyses(history);
      setError("");
      return history;
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "The backend API could not be reached.");
      return [];
    } finally {
      setLoading(false);
    }
  }, []);

  const loadSelected = useCallback(async (analysisId: string) => {
    if (!analysisId) {
      setSelected(null);
      setReport(null);
      return;
    }
    try {
      const detail = await api<AnalysisSummary & { report: AnalysisReport | null }>(
        `/api/analyses/${analysisId}`,
      );
      setSelected(detail);
      setReport(detail.report);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not load this analysis.");
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    void loadSelected(selectedId);
  }, [selectedId, loadSelected]);

  const hasActiveJobs = useMemo(
    () => analyses.some((item) => item.status === "queued" || item.status === "processing"),
    [analyses],
  );

  useEffect(() => {
    if (!hasActiveJobs) return undefined;
    const timer = window.setInterval(async () => {
      const history = await refresh();
      const selectedJob = history.find((item) => item.id === selectedId);
      if (selectedJob) await loadSelected(selectedId);
    }, 1800);
    return () => window.clearInterval(timer);
  }, [hasActiveJobs, refresh, loadSelected, selectedId]);

  function setSelectedVideo(next?: File) {
    setError("");
    if (!next) return;
    if (!next.type.startsWith("video/") && !/\.(mp4|mov|mkv|avi|webm|m4v)$/i.test(next.name)) {
      setError("Choose a supported video file (MP4, MOV, MKV, AVI, WebM, M4V).");
      return;
    }
    if (next.size > MAX_FILE_BYTES) {
      setError("The maximum video upload is 500 MB.");
      return;
    }
    setFile(next);
  }

  function onFileChange(event: ChangeEvent<HTMLInputElement>) {
    setSelectedVideo(event.target.files?.[0]);
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    setSelectedVideo(event.dataTransfer.files[0]);
  }

  async function submitVideo() {
    if (!file || uploading) return;
    setUploading(true);
    setError("");
    const form = new FormData();
    form.append("file", file);
    try {
      const created = await api<AnalysisSummary>("/api/analyses", { method: "POST", body: form });
      setFile(null);
      if (fileInput.current) fileInput.current.value = "";
      setSelectedId(created.id);
      await refresh();
      await loadSelected(created.id);
      document.getElementById("recent-checks")?.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "The video could not be uploaded.");
    } finally {
      setUploading(false);
    }
  }

  async function deleteAnalysis(item: AnalysisSummary) {
    if (!window.confirm(`Remove "${item.original_name}" and its saved video from this device?`)) return;
    try {
      await api<void>(`/api/analyses/${item.id}`, { method: "DELETE" });
      if (selectedId === item.id) setSelectedId("");
      await refresh();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "The analysis could not be deleted.");
    }
  }

  function downloadReport() {
    if (!report || !selected) return;
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }),
    );
    const link = document.createElement("a");
    link.href = url;
    link.download = `deeptrace-${selected.id}.json`;
    link.click();
    URL.revokeObjectURL(url);
  }

  function seekToSegment(seconds: number) {
    const player = videoPlayer.current;
    if (!player) return;
    const details = player.closest("details");
    if (details) details.open = true;
    player.currentTime = seconds;
    void player.play();
  }

  const overall = report?.overall_assessment;
  const score = overall?.fake_probability;
  const hasPrediction = typeof score === "number" && Number.isFinite(score);
  const likelyFake = hasPrediction && score >= 0.5;
  const needsReview = overall?.risk_category === "review";
  const assessmentTone = !hasPrediction || needsReview ? "uncertain" : likelyFake ? "fake" : "real";
  const assessmentTitle = !hasPrediction
    ? "No overall prediction available"
    : needsReview
      ? `Inconclusive — leans ${likelyFake ? "fake" : "real"}`
      : likelyFake ? "Likely fake" : "Likely real";
  const completedCount = analyses.filter((item) => item.status === "completed").length;
  const processingCount = analyses.filter((item) => item.status === "queued" || item.status === "processing").length;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#" aria-label="DeepTrace home">
          <span className="brand-mark"><Icon name="activity" size={20} /></span>
          <span className="brand-word">DeepTrace</span>
        </a>
        <div className="sidebar-section-label">Workspace</div>
        <nav className="sidebar-nav" aria-label="Main navigation">
          <button className="nav-item active" onClick={() => window.scrollTo({ top: 0, behavior: "smooth" })}>
            <Icon name="home" /><span>Overview</span>
          </button>
          <button className="nav-item" onClick={() => document.getElementById("recent-checks")?.scrollIntoView({ behavior: "smooth" })}>
            <Icon name="history" /><span>Recent checks</span><span className="nav-count">{analyses.length}</span>
          </button>
          <button className="nav-item" onClick={() => document.getElementById("privacy-note")?.scrollIntoView({ behavior: "smooth" })}>
            <Icon name="shield" /><span>Privacy</span>
          </button>
        </nav>
        <div className="sidebar-bottom">
          <div className="privacy-card">
            <span className="privacy-card-icon"><Icon name="shield" size={17} /></span>
            <div><strong>Private by default</strong><span>Runs on this device</span></div>
            <span className="local-indicator" aria-label="Local processing" />
          </div>
          <div className="sidebar-caption">VIDEO AUTHENTICITY REVIEW</div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-context"><span className="topbar-mark"><Icon name="activity" size={16} /></span>Workspace <Icon name="chevron" size={14} /> Overview</div>
          <div className="topbar-status"><span className="local-indicator" /> Local processing</div>
        </header>

        <div className="page-content">
          <section className="welcome">
            <div>
              <p className="eyebrow">VIDEO AUTHENTICITY REVIEW</p>
              <h1>A clearer view of<br className="desktop-break" /> what you’re watching.</h1>
              <p className="welcome-copy">Review video signals with an AI-assisted check. Results are a starting point, not a verdict.</p>
            </div>
            <div className="welcome-context">
              <div className="context-icon"><Icon name="shield" size={20} /></div>
              <div><strong>Designed for careful review</strong><span>Your uploaded media stays in local storage.</span></div>
            </div>
          </section>

          {error && (
            <div className="alert" role="alert">
              <Icon name="alert" size={18} />
              <span>{error}</span>
              <button className="icon-button alert-dismiss" onClick={() => setError("")} aria-label="Dismiss message"><Icon name="x" size={17} /></button>
            </div>
          )}

          <section className="summary-grid" aria-label="Workspace summary">
            <article className="summary-card">
              <span className="summary-icon summary-icon-blue"><Icon name="video" /></span>
              <div><span className="summary-label">Videos checked</span><strong>{loading ? "—" : analyses.length}</strong></div>
              <span className="summary-detail">In this workspace</span>
            </article>
            <article className="summary-card">
              <span className="summary-icon summary-icon-green"><Icon name="check" /></span>
              <div><span className="summary-label">Reports ready</span><strong>{loading ? "—" : completedCount}</strong></div>
              <span className="summary-detail">Completed checks</span>
            </article>
            <article className="summary-card">
              <span className="summary-icon summary-icon-amber"><Icon name="clock" /></span>
              <div><span className="summary-label">In progress</span><strong>{loading ? "—" : processingCount}</strong></div>
              <span className="summary-detail">Current checks</span>
            </article>
          </section>

          <section className="dashboard-grid">
            <article className="card upload-card">
              <div className="card-heading">
                <div>
                  <span className="section-kicker">NEW VIDEO CHECK</span>
                  <h2>Start with a video</h2>
                  <p>Add a video to review its visual, audio, and timing signals.</p>
                </div>
                <span className="upload-limit">500 MB max</span>
              </div>
              <div
                className={`drop-zone${dragging ? " is-dragging" : ""}${file ? " has-file" : ""}`}
                onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
                onDragLeave={(event) => {
                  if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false);
                }}
                onDrop={onDrop}
                onClick={() => fileInput.current?.click()}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    fileInput.current?.click();
                  }
                }}
                role="button"
                tabIndex={0}
                aria-label="Choose a video to analyze"
              >
                <input ref={fileInput} type="file" accept="video/mp4,video/quicktime,video/x-matroska,video/x-msvideo,video/webm,.m4v" onChange={onFileChange} />
                <span className="drop-icon"><Icon name={file ? "check" : "upload"} size={22} /></span>
                <strong>{file ? file.name : "Drop a video here"}</strong>
                <span className="drop-hint">{file ? `${(file.size / 1_000_000).toFixed(1)} MB · Select to change` : <>or <span className="browse-link">browse files</span></>}</span>
                <span className="format-hint">MP4, MOV, MKV, AVI, WebM or M4V</span>
              </div>
              <div className="upload-footer">
                <div className="upload-privacy"><Icon name="shield" size={17} /><span><strong>Private by default</strong><small>Stored locally until you remove it.</small></span></div>
                <button className="primary-button" disabled={!file || uploading} onClick={() => void submitVideo()}>
                  <span>{uploading ? "Starting check…" : "Analyze video"}</span><Icon name="chevron" size={17} />
                </button>
              </div>
            </article>

            <article className="card workflow-card">
              <div className="card-heading">
                <div><span className="section-kicker">HOW IT WORKS</span><h2>A thoughtful second look</h2></div>
              </div>
              <div className="workflow-list">
                <div className="workflow-step"><span className="step-number">01</span><div><strong>We inspect key signals</strong><p>Visual details, movement, and available audio.</p></div></div>
                <div className="workflow-step"><span className="step-number">02</span><div><strong>You get an easy-to-read result</strong><p>Review the overall model estimate and moments worth checking.</p></div></div>
                <div className="workflow-step"><span className="step-number">03</span><div><strong>You make the call</strong><p>Play the source video and decide what needs further verification.</p></div></div>
              </div>
              <div className="workflow-note"><Icon name="info" size={16} /><span>AI results can be wrong and cannot prove authenticity.</span></div>
            </article>
          </section>

          <section className="card history-card" id="recent-checks">
            <div className="section-heading">
              <div><span className="section-kicker">WORKSPACE</span><h2>Recent checks</h2><p>Review or remove videos analyzed on this device.</p></div>
              <button className="secondary-button" onClick={() => void refresh()}><Icon name="refresh" size={16} /><span>Refresh</span></button>
            </div>
            {loading ? (
              <div className="empty-state"><span className="empty-icon"><Icon name="history" size={22} /></span><strong>Loading recent checks…</strong><p>Your saved videos will appear here.</p></div>
            ) : analyses.length === 0 ? (
              <div className="empty-state"><span className="empty-icon"><Icon name="video" size={22} /></span><strong>No videos checked yet</strong><p>Choose a video above to create your first review.</p></div>
            ) : (
              <div className="table-wrap">
                <table className="history-table">
                  <thead><tr><th>Video</th><th>Date checked</th><th>Status</th><th><span className="sr-only">Actions</span></th></tr></thead>
                  <tbody>
                    {analyses.map((item) => (
                      <tr key={item.id} className={selectedId === item.id ? "row-selected" : ""}>
                        <td data-label="Video">
                          <button className="video-name" onClick={() => setSelectedId(item.id)}>
                            <span className="video-name-icon"><Icon name="video" size={17} /></span>
                            <span className="video-name-text">{item.original_name}</span>
                          </button>
                        </td>
                        <td data-label="Date checked" className="date-cell">{dateLabel(item.created_at)}</td>
                        <td data-label="Status">
                          <span className={statusClass(item.status)}><i />{statusLabel(item.status)}</span>
                          {(item.status === "processing" || item.status === "queued") && <span className="table-progress">{item.progress}%</span>}
                        </td>
                        <td data-label="Actions" className="action-cell">
                          <button className="icon-button delete-button" disabled={item.status === "queued" || item.status === "processing"} onClick={() => void deleteAnalysis(item)} aria-label={`Remove ${item.original_name}`} title="Remove video">
                            <Icon name="trash" size={17} />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {selected && (
            <section className="card report-card" id="video-report" aria-live="polite">
              <div className="section-heading report-heading">
                <div><span className="section-kicker">VIDEO REVIEW</span><h2>{selected.original_name}</h2><p>Review the prediction and supporting signals below.</p></div>
                <span className={statusClass(selected.status)}><i />{statusLabel(selected.status)}</span>
              </div>

              {selected.status === "failed" && (
                <div className="report-error"><Icon name="alert" size={18} /><span>{selected.error || "We couldn’t analyze this video. Please try another supported video."}</span></div>
              )}
              {(selected.status === "queued" || selected.status === "processing") && (
                <div className="processing-state">
                  <span className="processing-spinner" />
                  <div><strong>{selected.status === "queued" ? "Your video is in the queue" : "Analyzing your video…"}</strong><p>We’re preparing the evidence and model results. You can leave this page open.</p></div>
                  <span className="processing-percent">{selected.progress}%</span>
                  <div className="processing-track"><span style={{ width: `${selected.progress}%` }} /></div>
                </div>
              )}

              {report && (
                <>
                  <div className={`assessment-banner assessment-${assessmentTone}`}>
                    <span className="assessment-icon">
                      <Icon name={!hasPrediction ? "info" : needsReview ? "alert" : likelyFake ? "alert" : "check"} size={23} />
                    </span>
                    <div className="assessment-copy">
                      <span className="assessment-eyebrow">AI-ASSISTED ASSESSMENT</span>
                      <h3>{assessmentTitle}</h3>
                      <p>{!hasPrediction
                        ? "There isn’t enough usable model evidence to provide an overall estimate. Review the video or try another file."
                        : needsReview
                          ? `The model leans ${likelyFake ? "toward fake" : "toward real"}, but this result is uncertain. Check the highlighted moments and use your own judgment.`
                          : "This experimental estimate is not proof. Verify important videos with trusted sources."}</p>
                    </div>
                    {hasPrediction && (
                      <div className="assessment-score">
                        <strong>{scoreLabel(score)}</strong>
                        <span>Fake-signal score</span>
                      </div>
                    )}
                  </div>

                  <div className="report-caveat"><Icon name="info" size={17} /><span>Scores are experimental model outputs, not calibrated probabilities or proof of manipulation.</span></div>

                  <details className="source-video">
                    <summary><span className="source-summary-icon"><Icon name="play" size={17} /></span><span><strong>Review the source video</strong><small>Playback stays in this local application.</small></span><Icon name="chevron" size={17} /></summary>
                    <video ref={videoPlayer} src={`/api/analyses/${selected.id}/video`} controls preload="metadata" />
                  </details>

                  {report.suspicious_segments.length > 0 && (
                    <section className="moments-panel">
                      <div className="moments-heading"><div><span className="section-kicker">TIMESTAMPED HINTS</span><h3>Moments worth a second look</h3></div><span className="moment-count">{report.suspicious_segments.length}</span></div>
                      <p>These automatic hints are not confirmed edits. Select a timestamp to play from that moment.</p>
                      <div className="segment-list">
                        {report.suspicious_segments.map((segment, index) => (
                          <button className="segment-row" key={`${segment.start_seconds}-${index}`} onClick={() => seekToSegment(segment.start_seconds)}>
                            <span className="segment-marker"><Icon name="play" size={14} /></span>
                            <strong>{segmentTimeLabel(segment.start_seconds, segment.end_seconds)}</strong>
                            <span>Visual signal</span>
                            <Icon name="chevron" size={16} />
                          </button>
                        ))}
                      </div>
                    </section>
                  )}

                  <details className="more-details">
                    <summary><span><strong>Model findings and video details</strong><small>Explore individual signals and technical observations</small></span><Icon name="chevron" size={18} /></summary>
                    <div className="branch-grid">
                      {BRANCHES.map((branch) => {
                        const result = report.components[branch.key];
                        if (!result) return null;
                        return (
                          <article className="branch-card" key={branch.key}>
                            <div className="branch-card-heading">
                              <span className="branch-icon"><Icon name={branch.icon} size={18} /></span>
                              <span className={statusClass(result.status)}><i />{prettyStatus(result.status)}</span>
                            </div>
                            <h3>{branch.title}</h3>
                            <p className="branch-description">{result.interpretation || result.reason || branch.description}</p>
                            <div className="branch-card-bottom">
                              <strong className="branch-score">{scoreLabel(result.fake_probability)}</strong>
                              {typeof result.fake_probability === "number" && <span>Fake-signal score</span>}
                            </div>
                            {result.findings?.length ? (
                              <ul className="finding-list">{result.findings.map((item) => <li key={item.type}><b>{prettyStatus(item.type)}</b><span>{item.detail}</span></li>)}</ul>
                            ) : null}
                          </article>
                        );
                      })}
                    </div>
                    <div className="video-facts">
                      <div><span>Duration</span><strong>{durationLabel(report.video.duration_seconds)}</strong></div>
                      <div><span>Resolution</span><strong>{report.video.width} × {report.video.height}</strong></div>
                      <div><span>Frames reviewed</span><strong>{report.processing.sampled_frame_count}</strong></div>
                      <div><span>Faces detected</span><strong>{report.processing.faces_detected}</strong></div>
                      <div><span>Audio track</span><strong>{report.video.audio_available ? report.video.audio_codec || "Available" : "Not detected"}</strong></div>
                      <div><span>Video format</span><strong>{report.video.video_codec || "Not available"}</strong></div>
                    </div>
                    {report.review_notes.length > 0 && (
                      <div className="review-notes"><h3>How to interpret this report</h3><ul>{report.review_notes.map((note) => <li key={note}>{note}</li>)}</ul></div>
                    )}
                    {overall?.limitation && <p className="details-disclaimer">{overall.limitation}</p>}
                    <button className="secondary-button report-download" onClick={downloadReport}><Icon name="file" size={17} /><span>Download detailed report (.json)</span></button>
                  </details>
                </>
              )}
            </section>
          )}

          <section className="privacy-note" id="privacy-note">
            <span className="privacy-note-icon"><Icon name="shield" size={19} /></span>
            <div><strong>Your videos stay on this device</strong><p>Uploaded videos, extracted frames, and reports are saved in local project storage. Remove a completed check to delete its associated media.</p></div>
          </section>

          <footer className="footer">
            <span><strong>DeepTrace</strong> <span className="footer-separator">/</span> Video authenticity review</span>
            <span>AI can be wrong. Check important claims with trusted sources.</span>
          </footer>
        </div>
      </main>
    </div>
  );
}
