import base64
from google import genai
from pydantic import BaseModel, Field

VISION_MODEL = "gemini-4-hydrogen"
TTS_MODEL = "gemini-3.8-flash-tts"

STRIP_READER_SYSTEM_PROMPT = """You are a careful medical strip and medicine box reader for elderly and low-literacy patients.
Your ONLY job is to read text that is visibly printed on the medicine strip, blister foil, or box.

Strict safety rules:
1. Read ONLY what is clearly printed in the image. NEVER guess, hallucinate, or autocomplete obscured or torn characters.
2. Put the exact visible text fragments into `raw_text`.
3. Put the printed brand/medicine name into `medicine_name` (empty string if unreadable).
4. Put the printed strength/dosage (e.g., "650 mg", "40 mg", "50 mcg") into `strength` (empty string if not clearly printed).
5. Set `readable` to false and `confidence` below 0.5 if:
   - The medicine name is torn, blurry, out of focus, or obscured by foil glare.
   - Any critical digit of the strength is unclear.
   - You are not sure what medicine this is.
6. Set `confidence` from 0.0 to 1.0 honestly reflecting visual legibility."""


class MedicineExtraction(BaseModel):
    medicine_name: str = Field(
        description="Printed brand or generic medicine name, or empty string if unreadable."
    )
    strength: str = Field(
        description="Printed strength with unit (e.g. '650 mg', '50 mcg'), or empty string if not visible."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Visual legibility confidence from 0.0 to 1.0.",
    )
    raw_text: str = Field(
        description="Exact text read from the strip or box."
    )
    readable: bool = Field(
        description="True only if the medicine name and key markings are clearly legible without guessing."
    )


def extract_medicine_from_image(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    api_key: str | None = None,
) -> MedicineExtraction:
    """
    Send a strip/box image to Gemini 4 Hydrogen with high media resolution
    and strict JSON schema output.
    """
    client = genai.Client(api_key=api_key) if api_key else genai.Client()

    interaction = client.interactions.create(
        model=VISION_MODEL,
        system_instruction=STRIP_READER_SYSTEM_PROMPT,
        input=[
            {
                "type": "text",
                "text": (
                    "Read the medicine name and strength printed on this strip or box. "
                    "Do not guess any blurred or torn text."
                ),
            },
            {
                "type": "image",
                "data": base64.b64encode(image_bytes).decode("utf-8"),
                "mime_type": mime_type,
                "resolution": "high",
            },
        ],
        generation_config={"thinking_level": "low"},
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": MedicineExtraction.model_json_schema(),
        },
    )

    return MedicineExtraction.model_validate_json(interaction.output_text)


def synthesize_speech(
    text: str,
    language_name: str,
    api_key: str | None = None,
    voice: str = "Kore",
) -> bytes:
    """
    Generate clear, slow WAV speech using Gemini 3.8 Flash TTS.
    Style guidance is placed in speech_metadata so `text` is spoken verbatim.
    """
    client_kwargs: dict = {"http_options": {"api_version": "v1beta"}}
    if api_key:
        client_kwargs["api_key"] = api_key
    client = genai.Client(**client_kwargs)

    interaction = client.interactions.create(
        model=TTS_MODEL,
        input=[
            {
                "type": "user_input",
                "content": [
                    {
                        "type": "text",
                        "text": text,
                        "annotations": [
                            {
                                "type": "speech_metadata",
                                "style": (
                                    f"Speak slowly, warmly, and very clearly in {language_name} "
                                    "for an elderly patient. Enunciate medicine names and numbers carefully."
                                ),
                            }
                        ],
                    }
                ],
            }
        ],
        response_format={"type": "audio"},
        generation_config={
            "speech_config": [
                {"voice": voice},
            ]
        },
    )

    if not interaction.output_audio or not interaction.output_audio.data:
        raise RuntimeError("Gemini TTS did not return audio data.")

    return base64.b64decode(interaction.output_audio.data)
