import io
import os
import time
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from gemini_service import extract_medicine_from_image, synthesize_speech
from matcher import load_medicines, match_medicine

APP_DIR = Path(__file__).parent
CSV_PATH = APP_DIR / "medicines.csv"

LANGUAGES = {
    "Hindi (हिन्दी)": {
        "code": "hi",
        "tts_name": "Hindi",
        "csv_col": "dose_schedule_hi",
        "fallback": (
            "माफ़ कीजिए, यह दवाई स्पष्ट नहीं दिख रही है या सूची में नहीं मिली। "
            "कृपया अंदाज़ा न लगाएं और किसी फ़ार्मासिस्ट या डॉक्टर से पूछें।"
        ),
        "reminder_text": "नमस्ते, अब आपकी दवाई लेने का समय हो गया है। कृपया सही दवाई पानी के साथ लें।",
        "reminder_banner": "⏰ दवाई लेने का समय हो गया है!",
    },
    "Punjabi (ਪੰਜਾਬੀ)": {
        "code": "pa",
        "tts_name": "Punjabi",
        "csv_col": "dose_schedule_pa",
        "fallback": (
            "ਮਾਫ਼ ਕਰਨਾ, ਇਹ ਦਵਾਈ ਸਾਫ਼ ਨਹੀਂ ਦਿਖ ਰਹੀ ਜਾਂ ਸੂਚੀ ਵਿੱਚ ਨਹੀਂ ਮਿਲੀ। "
            "ਕਿਰਪਾ ਕਰਕੇ ਅੰਦਾਜ਼ਾ ਨਾ ਲਗਾਓ ਅਤੇ ਕਿਸੇ ਫ਼ਾਰਮਾਸਿਸਟ ਜਾਂ ਡਾਕਟਰ ਤੋਂ ਪੁੱਛੋ।"
        ),
        "reminder_text": "ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ, ਹੁਣ ਤੁਹਾਡੀ ਦਵਾਈ ਲੈਣ ਦਾ ਸਮਾਂ ਹੋ ਗਿਆ ਹੈ। ਕਿਰਪਾ ਕਰਕੇ ਸਹੀ ਦਵਾਈ ਪਾਣੀ ਨਾਲ ਲਓ।",
        "reminder_banner": "⏰ ਦਵਾਈ ਲੈਣ ਦਾ ਸਮਾਂ ਹੋ ਗਿਆ ਹੈ!",
    },
}

CONFIDENCE_THRESHOLD = 0.70

st.set_page_config(
    page_title="Medicine Strip Reader",
    page_icon="💊",
    layout="centered",
)

st.markdown(
    """
    <style>
    .big-card {
        padding: 1.1rem 1.25rem;
        border-radius: 14px;
        border: 2px solid #2e7d32;
        background-color: #f1f8e9;
        color: #1b5e20;
        font-size: 1.15rem;
        line-height: 1.6;
        margin: 0.75rem 0;
    }
    .warn-card {
        padding: 1.1rem 1.25rem;
        border-radius: 14px;
        border: 2px solid #c62828;
        background-color: #ffebee;
        color: #8e0000;
        font-size: 1.15rem;
        line-height: 1.6;
        margin: 0.75rem 0;
    }
    .stButton > button {
        width: 100%;
        min-height: 3.1rem;
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_api_key() -> str | None:
    if st.session_state.get("api_key_input"):
        return st.session_state["api_key_input"].strip()
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY")


def prepare_jpeg_bytes(raw_bytes: bytes, max_dim: int = 1600) -> bytes:
    """Fix phone EXIF orientation and re-encode cleanly as JPEG."""
    img = Image.open(io.BytesIO(raw_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((max_dim, max_dim))
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=90)
    return out.getvalue()


def get_tts_cached(text: str, language_name: str, api_key: str | None) -> bytes:
    cache: dict[tuple[str, str], bytes] = st.session_state.setdefault("tts_cache", {})
    key = (language_name, text)
    if key not in cache:
        cache[key] = synthesize_speech(text=text, language_name=language_name, api_key=api_key)
    return cache[key]


@st.cache_data
def cached_medicines() -> list[dict[str, str]]:
    return load_medicines(CSV_PATH)


@st.fragment(run_every=1)
def reminder_panel(lang_cfg: dict[str, str]) -> None:
    remind_at = st.session_state.get("remind_at")
    if not remind_at:
        return

    remaining = int(round(remind_at - time.time()))
    if remaining > 0:
        st.info(f"⏳ Dose reminder scheduled in **{remaining} seconds**...")
        if st.button("Cancel Reminder", key="cancel_rem"):
            st.session_state["remind_at"] = None
            st.session_state["reminder_audio"] = None
            st.rerun()
        return

    st.markdown(
        f'<div class="big-card"><strong>{lang_cfg["reminder_banner"]}</strong><br/>{lang_cfg["reminder_text"]}</div>',
        unsafe_allow_html=True,
    )
    rem_audio = st.session_state.get("reminder_audio")
    if rem_audio:
        st.audio(rem_audio, format="audio/wav", autoplay=True)
    if st.button("Done / Dismiss Reminder", key="dismiss_rem"):
        st.session_state["remind_at"] = None
        st.session_state["reminder_audio"] = None
        st.rerun()


# --- Sidebar settings ---
with st.sidebar:
    st.header("Settings")
    st.text_input(
        "Gemini API Key",
        type="password",
        key="api_key_input",
        help="Optional if GEMINI_API_KEY is already set in environment or Streamlit secrets.",
    )
    st.caption(
        "Tip for phone demos: use **Upload / Native Camera** for sharp macro focus on tiny strip text. "
        "Browser `st.camera_input` requires HTTPS on mobile."
    )

# --- Main UI ---
st.title("💊 Medicine Strip Reader")
st.caption("Point your camera at a medicine strip or box to hear what it is and how to take it.")

selected_lang = st.radio(
    "Choose Voice Language / भाषा चुनें / ਭਾਸ਼ਾ ਚੁਣੋ",
    options=list(LANGUAGES.keys()),
    horizontal=True,
)
lang_cfg = LANGUAGES[selected_lang]

st.subheader("1. Capture Medicine Strip")
uploaded_file = st.file_uploader(
    "📷 Take Photo or Upload Strip Image (recommended on phone)",
    type=["jpg", "jpeg", "png", "webp"],
)

with st.expander("Or use browser camera (needs HTTPS on phone)"):
    camera_file = st.camera_input("Point at medicine strip")

active_file = uploaded_file or camera_file

if active_file is not None:
    raw_bytes = active_file.getvalue()
    st.image(raw_bytes, caption="Captured strip", use_container_width=True)

    if st.button("🔍 Read & Verify Medicine", type="primary"):
        api_key = get_api_key()
        if not api_key:
            st.error("Please enter your Gemini API key in the sidebar (or set GEMINI_API_KEY).")
            st.stop()

        jpeg_bytes = prepare_jpeg_bytes(raw_bytes)
        medicines = cached_medicines()

        with st.spinner("Reading medicine strip..."):
            extraction = extract_medicine_from_image(jpeg_bytes, mime_type="image/jpeg", api_key=api_key)

        gate_passed = extraction.readable and extraction.confidence >= CONFIDENCE_THRESHOLD
        matched = (
            match_medicine(extraction.medicine_name, extraction.strength, medicines)
            if gate_passed
            else None
        )

        st.session_state["last_result"] = {
            "extraction": extraction.model_dump(),
            "gate_passed": gate_passed,
            "matched": matched,
        }

        # Clear previous spoken audio so it regenerates for the new scan/language
        st.session_state["last_spoken_key"] = None

result = st.session_state.get("last_result")
if result:
    extraction_data = result["extraction"]
    matched = result["matched"]
    api_key = get_api_key()

    st.subheader("2. Result & Voice Instructions")

    if matched:
        row = matched["row"]
        spoken_text = row[lang_cfg["csv_col"]]
        st.markdown(
            f"""
            <div class="big-card">
                <strong>✅ Verified Medicine:</strong> {row["name"]} ({row["strength"]})<br/>
                <strong>Use:</strong> {row["purpose_simple"]}<br/><br/>
                <strong>{selected_lang}:</strong><br/>{spoken_text}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        spoken_text = lang_cfg["fallback"]
        st.markdown(
            f"""
            <div class="warn-card">
                <strong>⚠️ Not Verified — Ask a Pharmacist</strong><br/><br/>
                {spoken_text}
            </div>
            """,
            unsafe_allow_html=True,
        )

    if api_key:
        with st.spinner(f"Generating {lang_cfg['tts_name']} voice..."):
            try:
                wav_bytes = get_tts_cached(spoken_text, lang_cfg["tts_name"], api_key)
                st.audio(wav_bytes, format="audio/wav", autoplay=True)
            except Exception as exc:
                st.warning(f"Could not generate voice audio: {exc}")

    with st.expander("Verification & Debug Details"):
        st.json(
            {
                "extracted": extraction_data,
                "confidence_gate_passed": result["gate_passed"],
                "confidence_threshold": CONFIDENCE_THRESHOLD,
                "dataset_match": matched,
            }
        )

st.divider()
st.subheader("3. Dose Reminder Demo")
if st.button("⏰ Remind Me in 1 Minute"):
    api_key = get_api_key()
    if not api_key:
        st.error("Please enter your Gemini API key in the sidebar first.")
    else:
        with st.spinner("Preparing reminder audio..."):
            rem_wav = get_tts_cached(lang_cfg["reminder_text"], lang_cfg["tts_name"], api_key)
        st.session_state["reminder_audio"] = rem_wav
        st.session_state["remind_at"] = time.time() + 60
        st.rerun()

reminder_panel(lang_cfg)
