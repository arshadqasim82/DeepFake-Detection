import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent, type DragEvent } from "react";

type AnalysisStatus = "queued" | "processing" | "completed" | "failed";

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

const BRANCHES = [
  { key: "spatial", title: "Visual clues", subtitle: "Details in faces and frames", icon: "◈" },
  { key: "temporal", title: "Movement", subtitle: "Changes from frame to frame", icon: "◷" },
  { key: "audio", title: "Audio clues", subtitle: "Signals in the sound", icon: "⌁" },
  { key: "av_sync", title: "Audio-video match", subtitle: "Whether sound and movement align", icon: "⇄" },
  { key: "forensic", title: "File details", subtitle: "Technical properties of the video", icon: "⌕" },
  { key: "fusion", title: "Overall prediction", subtitle: "Combined model estimate", icon: "✳" },
] as const;

const MAX_FILE_BYTES = 500_000_000;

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
    : date.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

function scoreLabel(value?: number | null) {
  return typeof value === "number" && Number.isFinite(value)
    ? `${(value * 100).toFixed(1)}%`
    : "—";
}

function statusClass(value: string) {
  return `status-pill status-${value.replace(/[^a-z]/g, "-")}`;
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
    if (selectedId) void loadSelected(selectedId);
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

  return (
    <div className="app">
      <aside className="sidebar">
        <a className="brand" href="#" aria-label="DeepFake Detection home">
          <span className="brand-symbol">D</span>
          <span>deeptrace<span className="acid">.</span></span>
        </a>
        <button className="nav-item active"><span>⌂</span> Video check</button>
        <button className="nav-item" onClick={() => document.getElementById("recent-checks")?.scrollIntoView({ behavior: "smooth" })}>
          <span>◷</span> Recent checks <b>{analyses.length}</b>
        </button>
        <button className="nav-item" onClick={() => document.getElementById("privacy-note")?.scrollIntoView({ behavior: "smooth" })}>
          <span>◇</span> Your privacy
        </button>
        <div className="sidebar-spacer" />
        <div className="local-card">
          <span className="online-dot" />
          <div><strong>Private by default</strong><small>Videos stay on this device</small></div>
        </div>
        <div className="sidebar-footer">A VIDEO REVIEW TOOL</div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb">Your video checker</div>
          <div className="privacy-badge"><span className="online-dot" /> Runs on this device</div>
        </header>

        <div className="content">
          <section className="welcome">
            <div>
              <div className="eyebrow"><span className="eyebrow-line" /> A HELPFUL SECOND LOOK</div>
              <h1>Could this video<br /><span>be misleading?</span></h1>
              <p>Get an AI-assisted check, then review the moments that stand out.</p>
            </div>
            <div className="welcome-art" aria-hidden="true">
              <div className="art-ring ring-one" /><div className="art-ring ring-two" />
              <div className="art-center">D<span>·</span></div>
            </div>
          </section>

          {error && <div className="alert" role="alert"><span>!</span>{error}<button onClick={() => setError("")}>Dismiss</button></div>}

          <section className="primary-grid">
            <div className="panel upload-panel">
              <div className="panel-heading">
                <div><span className="section-index">START HERE</span><h2>Check a video</h2></div>
                <span className="upload-limit">UP TO 500 MB</span>
              </div>
              <div
                className={`drop-zone${dragging ? " dragging" : ""}${file ? " selected-file" : ""}`}
                onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
                onDragLeave={() => setDragging(false)}
                onDrop={onDrop}
                onClick={() => fileInput.current?.click()}
                onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") fileInput.current?.click(); }}
                role="button"
                tabIndex={0}
                aria-label="Choose a video to analyze"
              >
                <input ref={fileInput} type="file" accept="video/mp4,video/quicktime,video/x-matroska,video/x-msvideo,video/webm,.m4v" onChange={onFileChange} />
                <span className="upload-glyph">{file ? "✓" : "↑"}</span>
                <strong>{file ? file.name : "Drop your video here"}</strong>
                <span>{file ? `${(file.size / 1_000_000).toFixed(1)} MB · click to change` : "or browse your device"}</span>
                <small>MP4 · MOV · MKV · AVI · WEBM · M4V</small>
              </div>
              <div className="upload-footer">
                <div><span className="shield">◇</span><span>Your video stays private <small>Stored here until you delete it.</small></span></div>
                <button className="primary-button" disabled={!file || uploading} onClick={() => void submitVideo()}>
                  {uploading ? "Starting check…" : "Check this video"} <span>→</span>
                </button>
              </div>
            </div>

            <div className="panel pipeline-panel">
              <div className="panel-heading"><div><span className="section-index">WHAT TO EXPECT</span><h2>A quick, simple review</h2></div></div>
              <div className="expect-list">
                <div><span>1</span><p><strong>We look for clues</strong><small>Visual details, movement and available audio.</small></p></div>
                <div><span>2</span><p><strong>You get a clear result</strong><small>See the model’s overall prediction and any moments to check.</small></p></div>
                <div><span>3</span><p><strong>You stay in control</strong><small>Review the video yourself and delete it whenever you like.</small></p></div>
              </div>
              <p className="plain-language-note">This tool can help you decide what to review. It can’t prove a video is real or fake.</p>
            </div>
          </section>

          <section className="panel history-panel" id="recent-checks">
            <div className="panel-heading history-heading">
              <div><span className="section-index">YOUR VIDEOS</span><h2>Recent checks</h2></div>
              <button className="subtle-button" onClick={() => void refresh()}>↻ Refresh list</button>
            </div>
            {analyses.length === 0 ? (
              <div className="empty-state"><span>◷</span><strong>No videos checked yet</strong><p>Your recent videos and results will appear here.</p></div>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead><tr><th>VIDEO</th><th>DATE CHECKED</th><th>STATUS</th><th /></tr></thead>
                  <tbody>
                    {analyses.map((item) => (
                      <tr key={item.id} className={selectedId === item.id ? "row-selected" : ""}>
                        <td><button className="video-name" onClick={() => setSelectedId(item.id)}><span className="video-file-icon">▣</span>{item.original_name}</button></td>
                        <td className="date-cell">{dateLabel(item.created_at)}</td>
                        <td><span className={statusClass(item.status)}><i />{item.status === "completed" ? "Report ready" : item.status === "failed" ? "Couldn't complete" : "Checking…"}</span></td>
                        <td><button className="delete-button" disabled={item.status === "queued" || item.status === "processing"} onClick={() => void deleteAnalysis(item)} aria-label={`Remove ${item.original_name}`} title="Remove video">×</button></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {selected && (
            <section className="panel report-panel" id="video-report" aria-live="polite">
              <div className="panel-heading report-heading">
                <div><span className="section-index">YOUR RESULT</span><h2>{selected.original_name}</h2></div>
                <div className="report-actions">
                  <span className={statusClass(selected.status)}><i />{selected.status === "completed" ? "Ready" : selected.status === "failed" ? "Needs attention" : "Checking…"}</span>
                </div>
              </div>
              {selected.status === "failed" && <div className="report-error">{selected.error || "We couldn’t check this video. Please try another supported video."}</div>}
              {(selected.status === "queued" || selected.status === "processing") && (
                <div className="processing-state"><div className="processing-spinner" /><div><strong>{selected.status === "queued" ? "Your video is next" : "Taking a closer look…"}</strong><p>This usually takes a little while. You can leave this page open.</p></div></div>
              )}
              {report && (
                <>
                  <div className={`assessment-banner${likelyFake ? " assessment-fake" : ""}${!hasPrediction ? " assessment-no-result" : ""}`}>
                    <div className={`assessment-mark ${!hasPrediction ? "assessment-pending" : likelyFake ? "assessment-mark-fake" : "assessment-ready"}`}>
                      {!hasPrediction ? "?" : likelyFake ? "!" : "✓"}
                    </div>
                    <div className="assessment-copy">
                      <small>OUR AI-ASSISTED PREDICTION</small>
                      <strong>{!hasPrediction ? "We couldn’t make an overall prediction" : likelyFake ? "Likely fake" : "Likely real"}</strong>
                      <p>{!hasPrediction
                        ? "Try another video with clear visuals. You can still review the video details below."
                        : needsReview
                          ? "The result is uncertain. Please review the highlighted moments and use your own judgment."
                          : "This is an experimental estimate, not proof. Check important videos against a trusted source."}</p>
                    </div>
                    <div className="assessment-score">
                      {hasPrediction && <><span>{scoreLabel(score)}</span><small>MODEL SIGNAL · NOT CERTAINTY</small></>}
                    </div>
                  </div>
                  <details className="source-video">
                    <summary>Play your video <span>Stays on this device</span></summary>
                    <video
                      ref={videoPlayer}
                      src={`/api/analyses/${selected.id}/video`}
                      controls
                      preload="metadata"
                    />
                  </details>
                  {report.suspicious_segments.length > 0 && (
                    <section className="moments-panel">
                      <div className="subpanel-heading"><h3>Moments worth a second look</h3><span>{report.suspicious_segments.length}</span></div>
                      <p>These are automatic hints, not confirmed edits. Select a moment to play from there.</p>
                      <div className="segment-list">
                        {report.suspicious_segments.map((segment, index) => (
                          <button className="segment-row" key={`${segment.start_seconds}-${index}`} onClick={() => seekToSegment(segment.start_seconds)}>
                            <span className="segment-marker">◆</span><strong>{segmentTimeLabel(segment.start_seconds, segment.end_seconds)}</strong>
                            <span>Review moment</span>
                          </button>
                        ))}
                      </div>
                    </section>
                  )}
                  <details className="more-details">
                    <summary>See more details about this result</summary>
                    <div className="branch-grid">
                      {BRANCHES.map((branch) => {
                        const result = report.components[branch.key];
                        if (!result) return null;
                        return (
                          <article className="branch-card" key={branch.key}>
                            <div className="branch-card-top"><span className="branch-icon">{branch.icon}</span><span className={statusClass(result.status)}><i />{prettyStatus(result.status)}</span></div>
                            <h3>{branch.title}</h3>
                            <strong className="branch-score">{scoreLabel(result.fake_probability)}</strong>
                            <p>{result.interpretation || result.reason || branch.subtitle}</p>
                            {result.findings?.length ? <ul className="finding-list">{result.findings.map((item) => <li key={item.type}><b>{prettyStatus(item.type)}</b> {item.detail}</li>)}</ul> : null}
                          </article>
                        );
                      })}
                    </div>
                    <div className="video-facts">
                      <div><small>VIDEO LENGTH</small><strong>{durationLabel(report.video.duration_seconds)}</strong></div>
                      <div><small>SIZE</small><strong>{report.video.width} × {report.video.height}</strong></div>
                      <div><small>FRAMES REVIEWED</small><strong>{report.processing.sampled_frame_count}</strong></div>
                      <div><small>FACES FOUND</small><strong>{report.processing.faces_detected}</strong></div>
                      <div><small>SOUND</small><strong>{report.video.audio_available ? "Available" : "None"}</strong></div>
                    </div>
                    <p className="details-disclaimer">{overall?.limitation} The moment markers can also be imperfect; use them as a guide, not a conclusion.</p>
                    <button className="subtle-button details-download" onClick={downloadReport}>Download detailed report (.json)</button>
                  </details>
                </>
              )}
            </section>
          )}

          <section className="privacy-note" id="privacy-note">
            <span className="shield">◇</span>
            <div><strong>Your video stays on this device</strong><p>It remains in your recent checks until you remove it. This tool is for guidance, not a substitute for trusted sources or expert review.</p></div>
          </section>

          <footer className="footer">
            <span>DEEPTRACE <b>·</b> VIDEO REVIEW</span>
            <span>AI can be wrong. Check important claims with trusted sources.</span>
          </footer>
        </div>
      </main>
    </div>
  );
}
