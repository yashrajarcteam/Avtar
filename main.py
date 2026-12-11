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

# Cheapest & fastest tier (~$0.0047/image). Flip QUALITY to "medium" (~$0.01) if "WHY" text or eyes need extra sharpness.
MODEL_ID = "gpt-image-2.5-flare"
QUALITY = "low"

if not OPENAI_API_KEY or OPENAI_API_KEY == "paste_your_openai_key_here":
    raise RuntimeError("Missing OPENAI_API_KEY in .env")

client = OpenAI(api_key=OPENAI_API_KEY)
BASE_DIR = Path(__file__).parent

# In-memory cache only (raw uploaded photos are NEVER written to disk)
AVATAR_RAM_CACHE: OrderedDict[str, str] = OrderedDict()
MAX_CACHE_ITEMS = 40

AVATAR_PROMPT = (
    "The person in the attached photo, redrawn as a flat vector illustration with clean bold outlines "
    "and soft flat shading:\n"
    "Framing: waist-up, centered in portrait orientation, body cropped cleanly by the bottom edge.\n"
    "Pose: body angled slightly inward, three-quarter view. Right hand raised to chest height, "
    "fingers gripping the bottom edge of a navy badge on a coral lanyard, presenting the badge toward the viewer.\n"
    "Head: level and straight, face nearly frontal, chin neutral. Eyes on the viewer.\n"
    "Eyes: keep the exact eye colour and shape from the attached photo. Never change them.\n"
    "Smile: always match the attached photo's own natural smile - slight or gentle, closed lips unless "
    "the photo shows teeth. No forced grin.\n"
    "Features: match the attached photo's face exactly.\n"
    "Clothing: exactly as seen in the photo.\n"
    'Badge: navy with a bold off-white "WHY" wordmark.\n'
    "Style: no circle, no frame, no gradients, no photorealism.\n"
    "Background: completely transparent background, no banner text or extra graphics."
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
