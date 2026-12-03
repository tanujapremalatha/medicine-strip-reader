# Medicine Strip Reader

Voice-first web app for elderly and low-literacy patients to identify medicine strips and hear verified dose instructions in **Hindi (हिन्दी)** or **Punjabi (ਪੰਜਾਬੀ)**.

## Stack
- **UI & Server:** Python + Streamlit (`app.py`)
- **Vision Extraction:** `gemini-4-hydrogen` via `google-genai` Interactions API (`resolution="high"`, `thinking_level="low"`, strict JSON schema)
- **Safety Verification:** Confidence/readability gate (`>= 0.70` and `readable=True`) + fuzzy name matching (`rapidfuzz`) + strict strength verification against `medicines.csv`
- **Voice Output:** `gemini-3.8-flash-tts` (`speech_metadata` pacing + `audio/wav` output)

## Setup & Run

```powershell
cd C:\Users\Tanuja\.gemini\antigravity\scratch\medicine-strip-reader
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:GEMINI_API_KEY="YOUR_API_KEY"
streamlit run app.py
```

## Phone Demo Tips
- **Camera quality:** On a phone browser, the **Take Photo / Upload Strip Image** control triggers your phone's native camera with macro autofocus, which reads tiny foil text much better than `st.camera_input`.
- **HTTPS requirement:** Browser `st.camera_input` only works on `localhost` or **HTTPS** (e.g., Streamlit Community Cloud).
- **Safety note:** The sample `medicines.csv` contains placeholder general descriptions for demonstration only. In any real deployment, schedules must be sourced from a verified pharmacy/prescription database.
