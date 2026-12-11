import base64
import hashlib
import io
import os
import time
from collections import OrderedDict
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from PIL import Image, ImageOps

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EVENT_REGISTER_URL = os.getenv(
    "EVENT_REGISTER_URL",
    "https://www.whybehaviourlab.com/why-behaviour-conference-2027",
)

# Cheapest & fastest tier (~$0.0047/image). Change QUALITY to "medium" if you want sharper "WHY" text or eyes.
MODEL_ID = "gpt-image-2.5-flare"
QUALITY = "low"

# Switch MOOD to "irrational" if you want the tilted-head, raised-brow smirk variant instead of calm.
MOOD = "calm"

MOOD_LINES = {
    "calm": "Mood & Head: calm neutral posture, head level and straight, eyes looking directly at the viewer.",
    "irrational": "Mood & Head: slight head tilt, one eyebrow raised, subtle asymmetric smirk, eyes glancing slightly off-camera.",
}

if not OPENAI_API_KEY or OPENAI_API_KEY == "paste_your_openai_key_here":
    raise RuntimeError("Missing OPENAI_API_KEY in .env")

client = OpenAI(api_key=OPENAI_API_KEY)
BASE_DIR = Path(__file__).parent

# In-memory cache only (raw uploaded photos are NEVER written to disk)
AVATAR_RAM_CACHE: OrderedDict[str, str] = OrderedDict()
MAX_CACHE_ITEMS = 40

AVATAR_PROMPT = (
    "Redraw the single person in the attached photo as a flat vector illustration.\n"
    "THE THREE FIDELITY LAWS (never break these):\n"
    "- EYES: keep the exact eye colour and shape from the attached photo. Never stylize or change them.\n"
    "- SMILE: always match the photo's own natural smile. Never force a grin.\n"
    "- CLOTHING: draw the exact clothing the person is actually wearing in the photo.\n"
    "- FACE & IDENTITY: preserve the person's exact face, skin tone, hairstyle, facial hair, and glasses (if worn).\n"
    "STYLE LOCK:\n"
    "- Flat vector illustration with clean bold outlines (#1B2A4A navy) and soft flat shading.\n"
    "- Use the brand palette for outlines, badge, lanyard, and accents: navy #1B2A4A, coral #E8663C, off-white #FAF3E6 "
    "(while keeping natural skin tone, hair, exact eye colour, and actual clothing faithful to the photo).\n"
    "- No circle, no frame around the person, no gradients, no photorealism.\n"
    '- Badge: navy (#1B2A4A) badge with a bold off-white (#FAF3E6) "WHY" wordmark, hanging on a coral (#E8663C) lanyard.\n'
    "POSE STANDARD:\n"
    "- Waist-up framing, centered in portrait orientation, body cropped cleanly by the bottom edge.\n"
    "- Body angled slightly inward in a three-quarter view; one hand raised to chest height, fingers gripping the bottom edge "
    "of the navy WHY badge, presenting it toward the camera.\n"
    f"- {MOOD_LINES[MOOD]}\n"
    "BACKGROUND: completely transparent background, no banner text, no props, no extra graphics."
)

app = FastAPI(title="WHY Behaviour Conference 2027 — Avatar Widget")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def allow_framer_embed(request: Request, call_next):
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = "frame-ancestors *;"
    return response


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


def generate_avatar_b64(photo_bytes: bytes) -> tuple[str, bool]:
    """Generates a trimmed transparent waist-up flat vector illustration as a base64 data URL."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(photo_bytes))).convert("RGB")
    img.thumbnail((512, 512))  # Single 512x512 vision tile = lowest OpenAI input cost

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    clean_bytes = buf.getvalue()

    cache_key = hashlib.sha256(
        clean_bytes + f"|{MODEL_ID}|{QUALITY}|{AVATAR_PROMPT}".encode()
    ).hexdigest()[:16]
    if cache_key in AVATAR_RAM_CACHE:
        AVATAR_RAM_CACHE.move_to_end(cache_key)
        return AVATAR_RAM_CACHE[cache_key], True

    buf.seek(0)
    buf.name = "photo.jpg"

    result = client.images.edit(
        model=MODEL_ID,
        image=[buf],
        prompt=AVATAR_PROMPT,
        size="1024x1536",
        quality=QUALITY,
        background="transparent",
        output_format="png",
    )

    if not result.data or not result.data[0].b64_json:
        raise RuntimeError("OpenAI did not return an image. Try a clearer photo.")

    raw_png = base64.b64decode(result.data[0].b64_json)
    avatar_img = Image.open(io.BytesIO(raw_png)).convert("RGBA")
    bbox = avatar_img.getbbox()
    if bbox:
        avatar_img = avatar_img.crop(bbox)

    out = io.BytesIO()
    avatar_img.save(out, format="PNG", optimize=True)
    data_url = "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")

    AVATAR_RAM_CACHE[cache_key] = data_url
    if len(AVATAR_RAM_CACHE) > MAX_CACHE_ITEMS:
        AVATAR_RAM_CACHE.popitem(last=False)

    return data_url, False


@app.get("/", response_class=HTMLResponse)
async def home():
    html = (BASE_DIR / "static" / "index.html").read_text(encoding="utf-8")
    return html.replace("__EVENT_REGISTER_URL__", EVENT_REGISTER_URL)


@app.post("/api/generate")
async def api_generate(photo: UploadFile = File(...)):
    started = time.perf_counter()
    try:
        photo_bytes = await photo.read()
        if not photo_bytes:
            raise HTTPException(status_code=400, detail="Empty file uploaded.")
        avatar_data_url, from_cache = generate_avatar_b64(photo_bytes)
        return JSONResponse(
            {
                "avatar_data_url": avatar_data_url,
                "cached": from_cache,
                "elapsed_seconds": round(time.perf_counter() - started, 2),
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
