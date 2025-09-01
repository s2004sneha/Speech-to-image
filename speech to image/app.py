import io
import os
import base64
import time
import requests
import streamlit as st
from dotenv import load_dotenv
from faster_whisper import WhisperModel

# -----------------------------
# CONFIG & UTILITIES
# -----------------------------
load_dotenv()
MONSTER_API_KEY = os.getenv("MONSTER_API_KEY", "")

st.set_page_config(
    page_title="Speech → Image (MonsterAPI)",
    page_icon="🎨",
    layout="centered"
)

st.title("🎙️ ➜ 🖼️  Speech to Image (MonsterAPI)")
st.caption("Upload any-language audio → transcribe → generate an image with MonsterAPI Text-to-Image")

# -----------------------------
# SPEECH-TO-TEXT (LOCAL, MULTILINGUAL)
# -----------------------------
@st.cache_resource(show_spinner=False)
def load_whisper(model_size="small"):
    # model sizes: tiny, base, small, medium, large-v2, large-v3
    return WhisperModel(model_size, compute_type="auto")

def transcribe_audio_local(audio_bytes: bytes, language: str | None = None) -> str:
    """
    Multilingual transcription using faster-whisper (local).
    If language is None, the model will auto-detect.
    """
    model = load_whisper("small")
    segments, info = model.transcribe(io.BytesIO(audio_bytes), language=language)
    text = "".join(seg.text for seg in segments).strip()
    return text

# -----------------------------
# OPTIONAL: MONSTERAPI WHISPER (STUB)
# -----------------------------
def transcribe_audio_monsterapi(audio_bytes: bytes, language: str | None = None) -> str:
    """
    If your MonsterAPI account has Whisper STT enabled, wire it here.
    Check exact endpoint/headers/payload in your MonsterAPI docs/postman collection.
    References indicate availability of Whisper v2/v3 on MonsterAPI. 
    https://www.postman.com/qblocks/monsterapi/overview (Whisper listed) 
    """
    # ---- Replace with your actual MonsterAPI STT endpoint & payload ----
    # Example structure (confirm in docs):
    # url = "https://api.monsterapi.ai/v1/speech-to-text/whisper"
    # files = {"file": ("audio.wav", audio_bytes, "audio/wav")}
    # data = {"translate": "false"}
    # if language:
    #     data["language"] = language
    # headers = {"Authorization": f"Bearer {MONSTER_API_KEY}"}
    # r = requests.post(url, headers=headers, files=files, data=data, timeout=120)
    # r.raise_for_status()
    # transcript = r.json().get("text", "").strip()
    # return transcript
    raise NotImplementedError("Wire your MonsterAPI Whisper STT endpoint here once enabled.")

# -----------------------------
# MONSTERAPI TEXT-TO-IMAGE
# -----------------------------
def monsterapi_txt2img(prompt: str,
                       negative_prompt: str = "",
                       width: int = 768,
                       height: int = 768,
                       guidance_scale: float = 7.5,
                       steps: int = 30,
                       samples: int = 1,
                       seed: int | None = None) -> list[bytes]:
    """
    Calls MonsterAPI Text-to-Image. 
    Exact fields/names may vary; confirm in MonsterAPI doc for your model (SD 1.5 / SDXL).
    This function attempts a common payload used by many SD APIs.
    """
    if not MONSTER_API_KEY:
        raise RuntimeError("MONSTER_API_KEY missing. Set it in your .env.")

    # Common MonsterAPI txt2img route in examples; confirm in your dashboard/docs.
    # Docs: MonsterAPI advertises a text-to-image REST API (SD 1.5/SDXL). 
    # See their text-to-image page or Postman network. 
    url = "https://api.monsterapi.ai/v1/generate/txt2img"  # verify in your account/docs.

    payload = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "guidance_scale": guidance_scale,
        "num_inference_steps": steps,
        "samples": samples
    }
    if seed is not None:
        payload["seed"] = seed

    headers = {
        "Authorization": f"Bearer {MONSTER_API_KEY}",
        "Content-Type": "application/json"
    }

    r = requests.post(url, json=payload, headers=headers, timeout=240)
    r.raise_for_status()
    data = r.json()

    # Depending on model/provider response:
    # - You might get base64 images, or URLs.
    # - We'll try common keys; adjust based on your actual response.
    images_b64 = []
    if "images" in data:
        # e.g. {"images": ["base64...", ...]}
        images_b64 = data["images"]
    elif "output" in data and isinstance(data["output"], list):
        # some providers return {"output": ["base64...", ...]}
        images_b64 = data["output"]
    elif "data" in data and isinstance(data["data"], list):
        images_b64 = data["data"]

    result_bytes = []
    for img_b64 in images_b64:
        try:
            result_bytes.append(base64.b64decode(img_b64))
        except Exception:
            # Sometimes API returns URLs; fetch them
            if isinstance(img_b64, str) and img_b64.startswith("http"):
                img_res = requests.get(img_b64, timeout=120)
                img_res.raise_for_status()
                result_bytes.append(img_res.content)

    if not result_bytes:
        raise RuntimeError(f"No images returned. Raw response keys: {list(data.keys())}")
    return result_bytes

# -----------------------------
# UI
# -----------------------------
with st.form("speech_to_image_form"):
    audio_file = st.file_uploader("Upload audio file (wav/mp3/m4a/webm)", type=["wav", "mp3", "m4a", "webm"])
    st.write("**Transcription backend:**")
    use_monsterapi_stt = st.checkbox("Use MonsterAPI Whisper (if enabled on your account)", value=False)
    lang_hint = st.text_input("Language hint (optional, e.g., 'hi' for Hindi, 'en' for English)", "")
    st.divider()
    st.write("**Generation options**")
    default_prompt_add = st.text_input("Prompt booster to append (optional)", "highly detailed, cinematic lighting, 4k, artstation")
    negative = st.text_input("Negative prompt (optional)", "blurry, low quality, distorted, watermark")
    col1, col2 = st.columns(2)
    with col1:
        width = st.number_input("Width", min_value=256, max_value=1536, value=768, step=64)
        guidance = st.slider("Guidance Scale", min_value=1.0, max_value=15.0, value=7.5, step=0.5)
        steps = st.slider("Steps", min_value=10, max_value=80, value=30, step=1)
    with col2:
        height = st.number_input("Height", min_value=256, max_value=1536, value=768, step=64)
        samples = st.slider("Number of images", min_value=1, max_value=4, value=1, step=1)
        seed = st.number_input("Seed (optional, 0 = random)", min_value=0, max_value=2**31-1, value=0, step=1)

    submitted = st.form_submit_button("Transcribe & Generate")

if submitted:
    if not audio_file:
        st.error("Please upload an audio file.")
        st.stop()

    try:
        audio_bytes = audio_file.read()

        # 1) Transcribe
        st.subheader("Step 1: Transcription")
        with st.spinner("Transcribing..."):
            if use_monsterapi_stt:
                try:
                    transcript = transcribe_audio_monsterapi(
                        audio_bytes, language=lang_hint or None
                    )
                except NotImplementedError:
                    st.warning("MonsterAPI STT stub not yet wired. Using local faster-whisper instead.")
                    transcript = transcribe_audio_local(audio_bytes, language=lang_hint or None)
            else:
                transcript = transcribe_audio_local(audio_bytes, language=lang_hint or None)

        if not transcript:
            st.error("Transcription failed or returned empty text.")
            st.stop()

        st.success("Transcription complete.")
        st.text_area("Transcript", transcript, height=150)

        # 2) Build prompt
        final_prompt = transcript.strip()
        if default_prompt_add.strip():
            final_prompt = f"{final_prompt}, {default_prompt_add.strip()}"

        st.subheader("Step 2: Generate Image")
        st.write("**Final prompt used:**")
        st.code(final_prompt)

        # 3) Generate with MonsterAPI Text-to-Image
        if seed == 0:
            seed_val = None
        else:
            seed_val = int(seed)

        with st.spinner("Generating image(s) with MonsterAPI..."):
            imgs = monsterapi_txt2img(
                prompt=final_prompt,
                negative_prompt=negative,
                width=int(width),
                height=int(height),
                guidance_scale=float(guidance),
                steps=int(steps),
                samples=int(samples),
                seed=seed_val,
            )

        # 4) Show results
        st.success("Generation complete!")
        for i, img_bytes in enumerate(imgs, start=1):
            st.image(img_bytes, caption=f"Generated Image {i}", use_column_width=True)
            st.download_button(
                label=f"Download Image {i}",
                data=img_bytes,
                file_name=f"speech2img_{int(time.time())}_{i}.png",
                mime="image/png"
            )

    except requests.HTTPError as e:
        st.error(f"HTTP error from MonsterAPI: {e}\nResponse: {getattr(e, 'response', None) and getattr(e.response, 'text', '')}")
    except Exception as ex:
        st.error(f"Error: {ex}")
