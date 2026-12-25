

import base64
from datetime import datetime
from io import BytesIO
from pathlib import Path

from PIL import Image
import streamlit as st
from ultralytics import YOLO



BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "best.pt"

# Drop your background image at assets/bg.jpg (or .png / .webp)
ASSETS_DIR = BASE_DIR / "assets"
BG_CANDIDATES = [
    ASSETS_DIR / "bg.jpg",
    ASSETS_DIR / "bg.jpeg",
    ASSETS_DIR / "bg.png",
    ASSETS_DIR / "bg.webp",
]

HISTORY_DIR = BASE_DIR / "detection_history"
ORIGINAL_DIR = HISTORY_DIR / "original"
RESULT_DIR = HISTORY_DIR / "results"

ASSETS_DIR.mkdir(parents=True, exist_ok=True)
ORIGINAL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)




st.set_page_config(
    page_title="RoadGuard AI",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def get_background_css() -> str:
    """Loads a local background image behind the entire app, with a clean fallback."""
    bg_path = next((p for p in BG_CANDIDATES if p.exists()), None)

    if bg_path is not None:
        mime_map = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
        }
        mime = mime_map.get(bg_path.suffix.lower(), "image/jpeg")
        encoded = base64.b64encode(bg_path.read_bytes()).decode("utf-8")
        bg_layer = f"""
            background-image:
                linear-gradient(180deg, rgba(9, 18, 28, 0.72) 0%, rgba(12, 24, 38, 0.82) 100%),
                url("data:{mime};base64,{encoded}");
            background-size: cover;
            background-position: center center;
            background-attachment: fixed;
            background-repeat: no-repeat;
        """
    else:
        # Fallback if no image is placed in assets/ yet
        bg_layer = """
            background:
                radial-gradient(circle at 15% 15%, rgba(56, 189, 248, 0.22), transparent 42%),
                radial-gradient(circle at 85% 20%, rgba(14, 165, 233, 0.18), transparent 45%),
                linear-gradient(135deg, #09131d 0%, #102336 55%, #0b1724 100%);
            background-attachment: fixed;
        """

    return f"""
    <style>
        /* Background behind EVERYTHING */
        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
            {bg_layer}
            color: #E8F1F8;
        }}

        [data-testid="stHeader"] {{
            background: transparent !important;
        }}

        /* Keep main container compact so controls & results stay above the fold */
        .block-container {{
            padding-top: 1.15rem !important;
            padding-bottom: 1.5rem !important;
            max-width: 1380px;
        }}

        /* Sidebar glass + hover */
        [data-testid="stSidebar"] > div:first-child {{
            background: rgba(11, 23, 36, 0.86) !important;
            backdrop-filter: blur(16px);
            border-right: 1px solid rgba(125, 211, 252, 0.18);
        }}

        /* Header bar */
        .rg-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            padding: 14px 20px;
            border-radius: 16px;
            background: rgba(13, 27, 42, 0.68);
            backdrop-filter: blur(14px);
            border: 1px solid rgba(186, 230, 253, 0.16);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.28);
            transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
            margin-bottom: 14px;
        }}
        .rg-header:hover {{
            transform: translateY(-2px);
            border-color: rgba(56, 189, 248, 0.55);
            box-shadow: 0 16px 38px rgba(2, 132, 199, 0.22);
        }}
        .rg-title {{
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #F0F9FF;
            margin: 0;
            line-height: 1.15;
        }}
        .rg-sub {{
            font-size: 0.9rem;
            color: #9EC5DF;
            margin: 2px 0 0 0;
        }}
        .rg-pill {{
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            color: #BAE6FD;
            background: rgba(2, 132, 199, 0.22);
            border: 1px solid rgba(125, 211, 252, 0.32);
            transition: all 0.2s ease;
            white-space: nowrap;
        }}
        .rg-pill:hover {{
            background: rgba(56, 189, 248, 0.35);
            transform: scale(1.04);
            color: #FFFFFF;
        }}

        /* Interactive glass panels */
        .rg-panel {{
            background: rgba(13, 27, 42, 0.66);
            backdrop-filter: blur(14px);
            border: 1px solid rgba(186, 230, 253, 0.16);
            border-radius: 16px;
            padding: 14px 16px;
            transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.24s ease,
                        box-shadow 0.24s ease,
                        background 0.24s ease;
        }}
        .rg-panel:hover {{
            transform: translateY(-3px);
            border-color: rgba(56, 189, 248, 0.55);
            background: rgba(16, 34, 53, 0.78);
            box-shadow: 0 14px 32px rgba(0, 0, 0, 0.35), 0 0 0 1px rgba(56, 189, 248, 0.18);
        }}

        /* File uploader hover */
        [data-testid="stFileUploaderDropzone"] {{
            background: rgba(10, 22, 36, 0.62) !important;
            border: 1.5px dashed rgba(125, 211, 252, 0.35) !important;
            border-radius: 14px !important;
            transition: all 0.22s ease !important;
        }}
        [data-testid="stFileUploaderDropzone"]:hover {{
            background: rgba(14, 34, 56, 0.85) !important;
            border-color: #38BDF8 !important;
            transform: translateY(-2px);
            box-shadow: 0 10px 24px rgba(2, 132, 199, 0.24);
        }}

        /* Buttons (Detect + Download) hover */
        .stButton > button, .stDownloadButton > button {{
            border-radius: 12px !important;
            font-weight: 700 !important;
            border: 1px solid rgba(125, 211, 252, 0.35) !important;
            transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1),
                        box-shadow 0.2s ease,
                        filter 0.2s ease !important;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            transform: translateY(-2px) scale(1.01) !important;
            box-shadow: 0 12px 26px rgba(14, 165, 233, 0.38) !important;
            filter: brightness(1.08);
        }}
        .stButton > button:active, .stDownloadButton > button:active {{
            transform: translateY(0px) scale(0.99) !important;
        }}

        /* Metrics hover */
        [data-testid="stMetric"] {{
            background: rgba(12, 26, 42, 0.72);
            border: 1px solid rgba(186, 230, 253, 0.16);
            border-radius: 12px;
            padding: 10px 14px;
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        }}
        [data-testid="stMetric"]:hover {{
            transform: translateY(-3px);
            border-color: #38BDF8;
            box-shadow: 0 10px 22px rgba(2, 132, 199, 0.22);
        }}

        /* Images hover zoom */
        [data-testid="stImage"] img {{
            border-radius: 12px;
            border: 1px solid rgba(186, 230, 253, 0.18);
            transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1),
                        box-shadow 0.28s ease,
                        border-color 0.28s ease;
        }}
        [data-testid="stImage"] img:hover {{
            transform: scale(1.018);
            border-color: rgba(56, 189, 248, 0.7);
            box-shadow: 0 14px 30px rgba(0, 0, 0, 0.45);
        }}

        /* Defect rows hover */
        .rg-defect-row {{
            padding: 8px 12px;
            margin-bottom: 8px;
            border-radius: 10px;
            background: rgba(15, 32, 51, 0.65);
            border: 1px solid rgba(186, 230, 253, 0.12);
            transition: transform 0.18s ease, border-color 0.18s ease, background 0.18s ease;
        }}
        .rg-defect-row:hover {{
            transform: translateX(4px);
            border-color: #38BDF8;
            background: rgba(21, 46, 73, 0.88);
        }}

        /* Expander hover */
        [data-testid="stExpander"] summary {{
            background: rgba(13, 27, 42, 0.68) !important;
            border-radius: 12px !important;
            border: 1px solid rgba(186, 230, 253, 0.16) !important;
            transition: all 0.2s ease !important;
        }}
        [data-testid="stExpander"] summary:hover {{
            border-color: #38BDF8 !important;
            transform: translateY(-1px);
        }}

        .rg-footer {{
            text-align: center;
            color: #9EC5DF;
            font-size: 0.82rem;
            padding: 10px 0 4px 0;
            opacity: 0.9;
        }}
    </style>
    """


st.markdown(get_background_css(), unsafe_allow_html=True)


# ==================================================
# 3. LOAD YOLO MODEL
# ==================================================

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


st.markdown(
    """
    <div class="rg-header">
        <div>
            <div class="rg-title">🛣️ RoadGuard AI</div>
            <div class="rg-sub">AI-Powered Road Defect Detection • YOLOv8 | Group 09</div>
        </div>
        <div class="rg-pill">Open sidebar (top-left) for settings</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.error(
        f"Model file not found: {MODEL_PATH.name}. "
        "Please place best.pt in the same folder as app.py."
    )
    st.stop()

try:
    model = load_model()
except Exception as error:
    st.error(f"Could not load the YOLO model: {error}")
    st.stop()


# ==================================================
# 4. SIDEBAR SETTINGS
# ==================================================

st.sidebar.title("⚙️ Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=1.00,
    value=0.10,
    step=0.05,
    help="Minimum confidence required for a detection.",
)

st.sidebar.info(
    "Lower confidence values allow more possible defects to be detected."
)

st.sidebar.caption(
    "Tip: Put a background image at `assets/bg.jpg` (or `.png` / `.webp`)."
)

st.sidebar.divider()
st.sidebar.markdown("### About RoadGuard AI")
st.sidebar.write(
    "RoadGuard AI uses a trained YOLOv8 object detection model to identify road defects."
)


# ==================================================
# 5. ABOVE-THE-FOLD WORKSPACE (UPLOAD + DETECT + SIDE-BY-SIDE RESULT)
# ==================================================

ctrl_left, ctrl_mid, ctrl_right = st.columns([2.4, 1.1, 1.1], vertical_alignment="center")

with ctrl_left:
    uploaded_file = st.file_uploader(
        "Upload road image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

with ctrl_mid:
    conf_inline = st.slider(
        "Confidence",
        min_value=0.05,
        max_value=1.00,
        value=confidence,
        step=0.05,
        key="inline_conf",
    )
    confidence = conf_inline

with ctrl_right:
    detect_clicked = st.button(
        "🔍 Detect Defects",
        type="primary",
        use_container_width=True,
        disabled=(uploaded_file is None),
    )

image = None
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    file_sig = f"{uploaded_file.name}_{uploaded_file.size}_{confidence:.2f}"
    if st.session_state.get("last_file_sig") != file_sig:
        st.session_state["last_file_sig"] = file_sig
        st.session_state.pop("latest_result", None)

    if detect_clicked:
        with st.spinner("Analyzing road image..."):
            try:
                results = model.predict(
                    source=image,
                    conf=confidence,
                    verbose=False,
                )
                result = results[0]

                annotated_array = result.plot()
                annotated_image = Image.fromarray(annotated_array[:, :, ::-1])

                boxes = result.boxes
                detection_count = len(boxes)

                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                original_path = ORIGINAL_DIR / f"{timestamp}.jpg"
                result_path = RESULT_DIR / f"{timestamp}.jpg"

                image.save(original_path)
                annotated_image.save(result_path)

                st.session_state["latest_result"] = {
                    "source_name": uploaded_file.name,
                    "image": annotated_image,
                    "count": detection_count,
                    "boxes": boxes,
                    "names": model.names,
                    "conf": confidence,
                }
            except Exception as error:
                st.error(f"Detection failed: {error}")


# Side-by-side layout: Original on left, Detected Result right next to it
has_result = (
    "latest_result" in st.session_state
    and uploaded_file is not None
    and st.session_state["latest_result"].get("source_name") == uploaded_file.name
)

img_col_1, img_col_2, detail_col = st.columns([1.35, 1.35, 1.0], gap="medium")

with img_col_1:
    st.markdown('<div class="rg-panel">', unsafe_allow_html=True)
    st.markdown("**Original Image**")
    if image is not None:
        st.image(image, use_container_width=True)
    else:
        st.caption("Upload a road photo above to begin.")
    st.markdown("</div>", unsafe_allow_html=True)

with img_col_2:
    st.markdown('<div class="rg-panel">', unsafe_allow_html=True)
    st.markdown("**Detected Defects Image**")
    if has_result:
        res_data = st.session_state["latest_result"]
        st.image(res_data["image"], use_container_width=True)
    else:
        st.caption("Click **Detect Defects** above to view annotated output here.")
    st.markdown("</div>", unsafe_allow_html=True)

with detail_col:
    st.markdown('<div class="rg-panel">', unsafe_allow_html=True)
    st.markdown("**Summary & Breakdown**")
    if has_result:
        data = st.session_state["latest_result"]
        m1, m2 = st.columns(2)
        m1.metric("Defects", data["count"])
        m2.metric("Conf.", f"{data['conf']:.0%}")

        if data["count"] > 0:
            for index, box in enumerate(data["boxes"]):
                class_id = int(box.cls[0])
                score = float(box.conf[0])
                class_name = data["names"][class_id]
                st.markdown(
                    f'<div class="rg-defect-row"><b>{index + 1}. {class_name}</b> '
                    f'<span style="float:right; color:#7DD3FC;">{score:.1%}</span></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.success("No road defects detected.")

        image_buffer = BytesIO()
        data["image"].save(image_buffer, format="JPEG")
        st.download_button(
            label="⬇️ Download Result",
            data=image_buffer.getvalue(),
            file_name="roadguard_detection.jpg",
            mime="image/jpeg",
            use_container_width=True,
        )
    else:
        st.caption("Metrics, defect list, and download appear here after detection.")
    st.markdown("</div>", unsafe_allow_html=True)


history_files = sorted(
    RESULT_DIR.glob("*.jpg"),
    key=lambda path: path.stat().st_mtime,
    reverse=True,
)

with st.expander(f"🕘 Detection History ({len(history_files)} saved)", expanded=False):
    if history_files:
        for history_image in history_files[:8]:
            original_path = ORIGINAL_DIR / history_image.name
            st.markdown(f"**{history_image.stem}**")
            h_left, h_right = st.columns(2)
            with h_left:
                if original_path.exists():
                    st.image(str(original_path), caption="Original", use_container_width=True)
            with h_right:
                st.image(str(history_image), caption="Detection result", use_container_width=True)
    else:
        st.info("No detection history available yet.")




st.markdown(
    """
    <div class="rg-footer">
        <b>RoadGuard AI</b> • Road Defect Detection Using Deep Learning • YOLOv8 | Group 09
    </div>
    """,
    unsafe_allow_html=True,
)