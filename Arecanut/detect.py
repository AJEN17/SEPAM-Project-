import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
import time

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Arecanut Detection System",
    page_icon="🌰",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap');

:root {
    --bg:        #0d1117;
    --surface:   #161b22;
    --border:    #30363d;
    --accent:    #d4a843;
    --accent2:   #e8c97e;
    --muted:     #8b949e;
    --text:      #e6edf3;
    --danger:    #f85149;
    --success:   #3fb950;
}

* { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'DM Mono', monospace;
    background-color: var(--bg);
    color: var(--text);
}

/* Hide default streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 2rem 2rem 2rem; max-width: 1200px; }

/* ── Hero header ── */
.hero {
    display: flex;
    align-items: center;
    gap: 1.2rem;
    padding: 2rem 0 1.2rem 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.hero-icon { font-size: 2.8rem; line-height: 1; }
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.9rem;
    font-weight: 800;
    color: var(--accent);
    margin: 0;
    letter-spacing: -0.5px;
}
.hero-sub {
    font-size: 0.78rem;
    color: var(--muted);
    margin: 0.15rem 0 0 0;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.badge {
    margin-left: auto;
    background: rgba(212,168,67,0.12);
    border: 1px solid var(--accent);
    color: var(--accent);
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    padding: 0.3rem 0.75rem;
    border-radius: 2px;
    letter-spacing: 0.1em;
}

/* ── Login card ── */
.login-wrap {
    display: flex;
    justify-content: center;
    padding: 3rem 0;
}
.login-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 2.5rem 2.8rem;
    width: 420px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
}
.login-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--accent);
    margin-bottom: 0.3rem;
}
.login-hint { font-size: 0.75rem; color: var(--muted); margin-bottom: 1.8rem; }

/* ── Mode selector cards ── */
.mode-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1.2rem;
    margin-bottom: 2rem;
}
.mode-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 1.5rem;
    cursor: pointer;
    transition: border-color 0.2s, background 0.2s;
    text-align: center;
}
.mode-card.active {
    border-color: var(--accent);
    background: rgba(212,168,67,0.07);
}
.mode-card:hover { border-color: var(--accent2); }
.mode-icon { font-size: 2.2rem; margin-bottom: 0.6rem; }
.mode-label {
    font-family: 'Syne', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    color: var(--text);
}
.mode-desc { font-size: 0.72rem; color: var(--muted); margin-top: 0.3rem; }

/* ── Stat pills ── */
.stat-row {
    display: flex;
    gap: 0.8rem;
    margin-bottom: 1.5rem;
    flex-wrap: wrap;
}
.stat {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0.4rem 0.9rem;
    font-size: 0.72rem;
    color: var(--muted);
}
.stat span { color: var(--accent); font-weight: 500; }

/* ── Section label ── */
.section-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.72rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--muted);
    border-left: 3px solid var(--accent);
    padding-left: 0.6rem;
    margin-bottom: 1rem;
}

/* ── Result box ── */
.result-meta {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 1rem 1.2rem;
    margin-top: 1rem;
    font-size: 0.8rem;
}
.det-row {
    display: flex;
    justify-content: space-between;
    padding: 0.3rem 0;
    border-bottom: 1px solid var(--border);
}
.det-row:last-child { border-bottom: none; }
.det-label { color: var(--muted); }
.det-val { color: var(--accent); font-weight: 500; }

/* ── Alert / info ── */
.info-box {
    background: rgba(212,168,67,0.07);
    border: 1px solid rgba(212,168,67,0.3);
    border-radius: 4px;
    padding: 0.75rem 1rem;
    font-size: 0.78rem;
    color: var(--accent2);
    margin-bottom: 1.2rem;
}

/* ── Streamlit widget overrides ── */
div[data-testid="stTextInput"] input,
div[data-testid="stPasswordInput"] input {
    background: #0d1117 !important;
    border: 1px solid var(--border) !important;
    border-radius: 4px !important;
    color: var(--text) !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.85rem !important;
}
div[data-testid="stTextInput"] input:focus,
div[data-testid="stPasswordInput"] input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 1px var(--accent) !important;
}
div[data-testid="stTextInput"] label,
div[data-testid="stPasswordInput"] label {
    color: var(--muted) !important;
    font-size: 0.75rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

div[data-testid="stButton"] button {
    background: var(--accent) !important;
    color: #0d1117 !important;
    border: none !important;
    border-radius: 4px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    padding: 0.55rem 1.4rem !important;
    letter-spacing: 0.05em;
    transition: background 0.2s !important;
}
div[data-testid="stButton"] button:hover {
    background: var(--accent2) !important;
}

div[data-testid="stFileUploader"] {
    background: var(--surface) !important;
    border: 1px dashed var(--border) !important;
    border-radius: 6px !important;
}

div[data-testid="stRadio"] label { color: var(--text) !important; font-size: 0.85rem !important; }
div[data-testid="stRadio"] > div { gap: 0.5rem !important; }

.stImage img { border-radius: 6px; border: 1px solid var(--border); }

div[data-testid="stAlert"] {
    background: rgba(248,81,73,0.1) !important;
    border: 1px solid rgba(248,81,73,0.3) !important;
    border-radius: 4px !important;
    color: var(--danger) !important;
}

div[data-testid="stSpinner"] { color: var(--accent) !important; }

/* scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ─── Constants ─────────────────────────────────────────────────────────────────
CREDENTIALS = {
    "admin": "arecanut123",
    "lakshan": "yolo2024",
    "sidharth": "detect@99",
}
MODEL_PATH = "runs/detect/train/weights/best.pt"

# ─── Session state init ────────────────────────────────────────────────────────
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "username" not in st.session_state:
    st.session_state.username = ""
if "mode" not in st.session_state:
    st.session_state.mode = "image"

# ─── Helper: load model ────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(path):
    try:
        from ultralytics import YOLO
        return YOLO(path), None
    except Exception as e:
        return None, str(e)

# ─── Helper: annotate image ───────────────────────────────────────────────────
def annotate_image(model, image_np):
    results = model(image_np)
    detections = []
    annotated = image_np.copy()

    if results[0].boxes.shape[0] > 0:
        for box in results[0].boxes.data:
            conf = box[4].item()
            cls  = int(box[5].item())
            label = model.names[cls]
            x1, y1, x2, y2 = map(int, box[:4])

            # Box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (212, 168, 67), 2)
            # Label background
            txt = f"{label}: {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw + 8, y1), (212, 168, 67), -1)
            cv2.putText(annotated, txt, (x1 + 4, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (13, 17, 23), 1, cv2.LINE_AA)

            detections.append({"label": label, "conf": conf,
                                "bbox": (x1, y1, x2, y2)})
    return annotated, detections

# ═══════════════════════════════════════════════════════════════════════════════
# HEADER (always shown)
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
  <div class="hero-icon">🌰</div>
  <div>
    <p class="hero-title">Arecanut Detection System</p>
    <p class="hero-sub">YOLOv8m · Real-time Computer Vision · 93% Accuracy</p>
  </div>
  <div class="badge">v1.0 · YOLO</div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# LOGIN SCREEN
# ═══════════════════════════════════════════════════════════════════════════════
if not st.session_state.authenticated:

    col_l, col_c, col_r = st.columns([1, 1.4, 1])
    with col_c:
        st.markdown("""
        <div class="login-title">Sign in to continue</div>
        <div class="login-hint">Access restricted — authorised personnel only</div>
        """, unsafe_allow_html=True)

        username = st.text_input("Username", placeholder="Enter username")
        password = st.text_input("Password", type="password", placeholder="Enter password")

        if st.button("→  Sign In", use_container_width=True):
            if username in CREDENTIALS and CREDENTIALS[username] == password:
                st.session_state.authenticated = True
                st.session_state.username = username
                st.rerun()
            else:
                st.error("Invalid credentials. Please try again.")

        st.markdown("""
        <div style="margin-top:1.8rem; padding-top:1.2rem; border-top:1px solid #30363d;
                    font-size:0.7rem; color:#8b949e; text-align:center; line-height:1.8;">
            Built by Lakshan Krithik · Sidharth A · Ajendra Charuvila<br>
            Dept of Computer Science · Roboflow · YOLOv8
        </div>
        """, unsafe_allow_html=True)

    st.stop()

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN APP  (post-login)
# ═══════════════════════════════════════════════════════════════════════════════

# Top bar: user info + logout
col_info, col_logout = st.columns([8, 1])
with col_info:
    st.markdown(f"""
    <div class="stat-row">
        <div class="stat">User: <span>{st.session_state.username}</span></div>
        <div class="stat">Model: <span>YOLOv8m</span></div>
        <div class="stat">Accuracy: <span>93%</span></div>
        <div class="stat">Precision: <span>94%</span></div>
        <div class="stat">Epochs: <span>200–250</span></div>
    </div>
    """, unsafe_allow_html=True)
with col_logout:
    if st.button("Sign out"):
        st.session_state.authenticated = False
        st.session_state.username = ""
        st.rerun()

# ─── Mode selector ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">Select Detection Mode</div>', unsafe_allow_html=True)

mode_col1, mode_col2 = st.columns(2)
with mode_col1:
    card1_active = "active" if st.session_state.mode == "image" else ""
    st.markdown(f"""
    <div class="mode-card {card1_active}">
        <div class="mode-icon">🖼️</div>
        <div class="mode-label">Image Upload</div>
        <div class="mode-desc">Upload a JPG/PNG image and get annotated results instantly</div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("Use Image Upload", use_container_width=True, key="btn_image"):
        st.session_state.mode = "image"
        st.rerun()

with mode_col2:
    card2_active = "active" if st.session_state.mode == "camera" else ""
    st.markdown(f"""
    <div class="mode-card {card2_active}">
        <div class="mode-icon">📷</div>
        <div class="mode-label">Live Camera</div>
        <div class="mode-desc">Stream from your webcam for real-time arecanut detection</div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("Use Live Camera", use_container_width=True, key="btn_cam"):
        st.session_state.mode = "camera"
        st.rerun()

st.markdown("<hr style='border-color:#30363d; margin: 1.5rem 0;'>", unsafe_allow_html=True)

# ─── Load model ────────────────────────────────────────────────────────────────
model, model_err = load_model(MODEL_PATH)

if model_err or model is None:
    st.markdown(f"""
    <div class="info-box">
        ⚠️ Model not found at <code>{MODEL_PATH}</code>.<br>
        Make sure <code>best.pt</code> is present and the path is correct.
        Running in <strong>demo / preview mode</strong> — detections won't be live.
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# MODE: IMAGE UPLOAD
# ═══════════════════════════════════════════════════════════════════════════════
if st.session_state.mode == "image":
    st.markdown('<div class="section-label">Image Upload Detection</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drop or browse an image (JPG · PNG · JPEG)",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        img_bgr    = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img_rgb    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        left_col, right_col = st.columns(2)

        with left_col:
            st.markdown('<div class="section-label">Original Image</div>', unsafe_allow_html=True)
            st.image(img_rgb, use_column_width=True)

        with right_col:
            st.markdown('<div class="section-label">Detection Result</div>', unsafe_allow_html=True)

            if model is None:
                st.image(img_rgb, use_column_width=True)
                st.info("Model unavailable — showing original image. Load best.pt to see annotations.")
            else:
                with st.spinner("Running inference…"):
                    annotated_bgr, detections = annotate_image(model, img_bgr)
                    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

                st.image(annotated_rgb, use_column_width=True)

                # Detection metadata
                if detections:
                    st.markdown(f"""
                    <div class="result-meta">
                        <div class="det-row">
                            <span class="det-label">Objects Detected</span>
                            <span class="det-val">{len(detections)}</span>
                        </div>
                    """, unsafe_allow_html=True)
                    for i, d in enumerate(detections):
                        x1,y1,x2,y2 = d["bbox"]
                        st.markdown(f"""
                        <div class="det-row">
                            <span class="det-label">#{i+1} {d['label']}</span>
                            <span class="det-val">{d['conf']*100:.1f}%  |  [{x1},{y1},{x2},{y2}]</span>
                        </div>
                        """, unsafe_allow_html=True)
                    st.markdown("</div>", unsafe_allow_html=True)

                    # Download annotated image
                    _, buf = cv2.imencode(".jpg", annotated_bgr)
                    st.download_button(
                        "⬇  Download Annotated Image",
                        data=buf.tobytes(),
                        file_name="arecanut_detected.jpg",
                        mime="image/jpeg",
                        use_container_width=True,
                    )
                else:
                    st.markdown("""
                    <div class="result-meta">
                        <div class="det-row">
                            <span class="det-label">Objects Detected</span>
                            <span class="det-val" style="color:#f85149">0 — None found</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# MODE: LIVE CAMERA
# ═══════════════════════════════════════════════════════════════════════════════
else:
    st.markdown('<div class="section-label">Live Camera Detection</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        📡 Live feed reads frames from your webcam via OpenCV.
        Press <strong>Stop Camera</strong> to end the session.
        Detection runs on every captured frame.
    </div>
    """, unsafe_allow_html=True)

    cam_col, meta_col = st.columns([3, 1])

    with cam_col:
        frame_placeholder = st.empty()

    with meta_col:
        st.markdown('<div class="section-label">Live Stats</div>', unsafe_allow_html=True)
        count_ph  = st.empty()
        fps_ph    = st.empty()
        label_ph  = st.empty()
        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        stop_btn  = st.button("⬛  Stop Camera", use_container_width=True, key="stop_cam")

    if not stop_btn:
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("❌ Could not open webcam. Check that a camera is connected and not in use by another app.")
        else:
            frame_count  = 0
            start_time   = time.time()
            run_camera   = True

            while run_camera:
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to grab frame from webcam.")
                    break

                frame_count += 1
                elapsed = time.time() - start_time
                fps     = frame_count / elapsed if elapsed > 0 else 0

                if model is not None:
                    annotated, detections = annotate_image(model, frame)
                    display_bgr = annotated
                else:
                    display_bgr = frame
                    detections  = []

                display_rgb = cv2.cvtColor(display_bgr, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(display_rgb, channels="RGB", use_column_width=True)

                labels = list({d["label"] for d in detections})
                count_ph.markdown(f"""
                <div class="result-meta">
                  <div class="det-row"><span class="det-label">Detected</span>
                    <span class="det-val">{len(detections)}</span></div>
                  <div class="det-row"><span class="det-label">FPS</span>
                    <span class="det-val">{fps:.1f}</span></div>
                  <div class="det-row"><span class="det-label">Frame</span>
                    <span class="det-val">#{frame_count}</span></div>
                </div>
                """, unsafe_allow_html=True)

                if labels:
                    label_ph.markdown(
                        "<br>".join([f"🌰 <b style='color:#d4a843'>{l}</b>" for l in labels]),
                        unsafe_allow_html=True
                    )
                else:
                    label_ph.markdown("<span style='color:#8b949e;font-size:0.75rem'>No objects</span>",
                                      unsafe_allow_html=True)

                # Allow Streamlit to check for button press
                if frame_count % 10 == 0:
                    if stop_btn:
                        run_camera = False

            cap.release()
            frame_placeholder.empty()
            st.success("Camera session ended.")

# ─── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-top:3rem; padding-top:1.2rem; border-top:1px solid #30363d;
            font-size:0.68rem; color:#8b949e; display:flex;
            justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
    <span>🌰 Arecanut Detection System · YOLOv8m · 93% Accuracy · Roboflow Dataset</span>
    <span>Lakshan Krithik &nbsp;·&nbsp; Sidharth A &nbsp;·&nbsp; Ajendra Charuvila</span>
</div>
""", unsafe_allow_html=True)