"""
config.py — Hugging Face only configuration.

Detection:   google/vit-base-patch16-224        (HF image classification, free)
Generation:  meta-llama/Llama-3.1-8B:cerebras  (fast, free)
             Qwen/Qwen2.5-72B:novita            (quality fallback, free)
"""

import os
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

# ── API Key ────────────────────────────────────────────────────────────────────
HF_API_KEY = os.environ.get("HF_API_KEY", "YOUR_HF_API_KEY_HERE")
HF_HEADERS = {"Authorization": f"Bearer {HF_API_KEY}"}

# ── Detection — HF image classification ───────────────────────────────────────
HF_IMG_CLASS_URL = (
    "https://router.huggingface.co/hf-inference/models/"
    "google/vit-base-patch16-224"
)
HF_TOP_K           = 20
HF_SCORE_THRESHOLD = 0.03

IMAGENET_TO_MATERIAL: dict[str, str] = {
    "bottle":      "plastic bottle",
    "plastic bag": "plastic bag",
    "paper bag":   "paper bag",
    "cardboard":   "cardboard",
    "carton":      "cardboard",
    "box":         "cardboard box",
    "can":         "metal can",
    "tin":         "tin can",
    "jar":         "glass jar",
    "glass":       "glass",
    "cup":         "plastic cup",
    "bucket":      "plastic bucket",
    "wood":        "wood scrap",
    "plank":       "wooden plank",
    "lumber":      "wood scrap",
    "fabric":      "fabric",
    "cloth":       "cloth",
    "textile":     "fabric",
    "wire":        "wire",
    "cable":       "wire",
    "rope":        "rope",
    "foam":        "foam",
    "rubber":      "rubber",
    "tire":        "old tire",
    "newspaper":   "newspaper",
    "paper":       "paper",
    "magazine":    "magazine",
    "book":        "old book",
    "egg":         "egg carton",
    "cork":        "cork",
    "bamboo":      "bamboo",
    "ceramic":     "broken ceramic",
    "pot":         "broken ceramic",
    "metal":       "metal scrap",
    "steel":       "metal scrap",
    "aluminum":    "aluminum",
    "iron":        "metal scrap",
    "electronic":  "old electronics",
    "circuit":     "old electronics",
    "keyboard":    "old electronics",
    "monitor":     "old electronics",
    "computer":    "old electronics",
    "phone":       "old electronics",
}

# ── Generation — HF LLM via router ────────────────────────────────────────────
# Tested working free providers (May 2025):
#   cerebras — very fast, Llama-3.1-8B
#   novita   — Qwen2.5-72B, higher quality but slower
HF_CHAT_URL = "https://router.huggingface.co/v1/chat/completions"
HF_LLM_MODELS = [
    "meta-llama/Llama-3.1-8B-Instruct:cerebras",  # primary: fast + free
    "Qwen/Qwen2.5-72B-Instruct:novita",            # fallback: quality + free
]

# ── Image generation ──────────────────────────────────────────────────────────
# SD3-medium: better quality & more realistic than FLUX.1-schnell (tested ✅)
HF_IMG_GEN_URL     = (
    "https://router.huggingface.co/hf-inference/models/"
    "stabilityai/stable-diffusion-3-medium-diffusers"
)
HF_IMG_GEN_TIMEOUT = 120

# ── App Settings ───────────────────────────────────────────────────────────────
ALLOWED_EXTENSIONS    = {"png", "jpg", "jpeg", "webp", "gif"}
MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024
REQUEST_TIMEOUT_SEC   = 60


def validate_keys() -> list[str]:
    issues = []
    if not HF_API_KEY or HF_API_KEY == "YOUR_HF_API_KEY_HERE":
        issues.append("HF_API_KEY not set — both detection and generation will fail.")
    return issues
