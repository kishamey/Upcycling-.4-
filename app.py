"""
app.py — Upcycle AI Generator (Hugging Face only, no Gemini needed)

Detection:   HF ViT image classification (google/vit-base-patch16-224)
Generation:  HF LLM via router — Llama-3.1-8B on Cerebras (primary, fast)
                                  Qwen2.5-72B on Novita (fallback, quality)
"""

import json
import re
import base64
import random
import requests
from flask import Flask, request, jsonify, render_template

from config import (
    HF_HEADERS,
    HF_IMG_CLASS_URL,
    HF_TOP_K,
    HF_SCORE_THRESHOLD,
    IMAGENET_TO_MATERIAL,
    HF_CHAT_URL,
    HF_LLM_MODELS,
    HF_IMG_GEN_URL,
    HF_IMG_GEN_TIMEOUT,
    ALLOWED_EXTENSIONS,
    MAX_UPLOAD_SIZE_BYTES,
    REQUEST_TIMEOUT_SEC,
    validate_keys,
)

app = Flask(__name__, template_folder=".")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE_BYTES

for w in validate_keys():
    print(f"[CONFIG WARNING] {w}")


# ── Utilities ──────────────────────────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def clean_json(raw: str) -> str:
    return re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()


# ── Detection — HF ViT ────────────────────────────────────────────────────────

def hf_classify_image(image_bytes: bytes) -> list[str]:
    """Send raw image bytes to HF ViT, return matched material names."""
    resp = requests.post(
        HF_IMG_CLASS_URL,
        headers={
            "Authorization": HF_HEADERS["Authorization"],
            "Content-Type":  "application/octet-stream",
        },
        params={"top_k": HF_TOP_K},
        data=image_bytes,
        timeout=REQUEST_TIMEOUT_SEC,
    )
    resp.raise_for_status()
    results = resp.json()

    if not isinstance(results, list):
        return []

    seen: set[str] = set()
    materials: list[str] = []
    for item in results:
        label = item.get("label", "").lower()
        score = item.get("score", 0.0)
        if score < HF_SCORE_THRESHOLD:
            continue
        for keyword, material_name in IMAGENET_TO_MATERIAL.items():
            if keyword in label and material_name not in seen:
                seen.add(material_name)
                materials.append(material_name)
                break
    return materials


# ── Generation — HF LLM with provider fallback ────────────────────────────────

def hf_generate(prompt: str) -> str:
    """
    Try each model in HF_LLM_MODELS in order.
    Returns the first successful response text.
    """
    last_error = "No models available."
    for model in HF_LLM_MODELS:
        try:
            resp = requests.post(
                HF_CHAT_URL,
                headers={**HF_HEADERS, "Content-Type": "application/json"},
                json={
                    "model":       model,
                    "messages":    [{"role": "user", "content": prompt}],
                    "max_tokens":  4096,
                    "temperature": 0.7,
                },
                timeout=REQUEST_TIMEOUT_SEC,
            )
            if resp.status_code in (429, 503):
                print(f"[HF] {model} unavailable ({resp.status_code}), trying next…")
                last_error = f"{model} returned {resp.status_code}"
                continue
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"[HF] {model} error: {e}, trying next…")
            last_error = str(e)
            continue

    raise RuntimeError(f"All generation models failed. Last error: {last_error}")


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/detect-materials", methods=["POST"])
def detect_materials():
    """Detect scrap materials from an uploaded image using HF ViT."""
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    if not file.filename or not allowed_file(file.filename):
        return jsonify({"error": "Invalid or unsupported file type."}), 400

    try:
        materials = hf_classify_image(file.read())
    except requests.exceptions.HTTPError as e:
        status = e.response.status_code if e.response is not None else "?"
        if status == 403:
            return jsonify({
                "error": (
                    "HF token missing 'Inference Providers' permission. "
                    "Go to huggingface.co/settings/tokens → Fine-grained token → "
                    "enable 'Make calls to Inference Providers' → update HF_API_KEY in .env"
                )
            }), 403
        return jsonify({"error": f"Detection failed (HTTP {status}): {e}"}), 500
    except Exception as e:
        return jsonify({"error": f"Detection failed: {e}"}), 500

    if not materials:
        return jsonify({
            "materials": [],
            "warning": "No recognizable scrap materials detected. Try typing them manually.",
        })
    return jsonify({"materials": materials})


@app.route("/generate-projects", methods=["POST"])
def generate_projects():
    """Generate 6 DIY upcycling project ideas using HF LLM."""
    data      = request.get_json(silent=True) or {}
    materials = data.get("materials", [])

    if not materials:
        return jsonify({"error": "Provide at least one material."}), 400

    prompt = (
        "You are a creative upcycling and DIY project generator. "
        f"The user has these scrap/recyclable materials: {', '.join(materials)}. "
        "Generate exactly 6 unique, practical, and creative DIY upcycling project ideas "
        "that can be made primarily from these materials. "
        "For each project return a JSON object with these exact keys:\n"
        "  - title (string): short catchy project name\n"
        "  - description (string): 2-3 sentence description\n"
        "  - materials_used (array of strings): which of the provided materials are used\n"
        "  - difficulty (string): Easy | Medium | Hard\n"
        "  - estimated_time (string): e.g. '1-2 hours'\n"
        "  - steps (array of strings): 4-6 concise step-by-step instructions\n"
        "  - emoji (string): one relevant emoji for the project\n"
        "Return ONLY a valid JSON array of 6 objects, no extra text or markdown."
    )

    try:
        raw      = hf_generate(prompt)
        raw      = clean_json(raw)
        projects = json.loads(raw)
        if not isinstance(projects, list):
            raise ValueError("Expected a JSON array")
        return jsonify({"projects": projects})
    except Exception as e:
        return jsonify({"error": f"Project generation failed: {e}"}), 500


@app.route("/generate-image", methods=["POST"])
def generate_image():
    """
    Generate a realistic preview image of a finished DIY project.
    Uses SD3-medium with a detailed, structured prompt for best quality.
    """
    data      = request.get_json(silent=True) or {}
    title     = data.get("title", "")
    materials = data.get("materials_used", [])
    steps     = data.get("steps", [])

    if not title:
        return jsonify({"error": "Project title is required."}), 400

    mat_str = ", ".join(materials[:5]) if materials else "recycled materials"

    # Rotate through different visual styles so each regeneration looks different
    styles = [
        "sitting on a neutral light wooden table, soft natural window lighting from the left",
        "placed on a white marble surface, bright studio lighting, clean minimal background",
        "on a rustic wooden shelf with soft bokeh background, warm afternoon light",
        "outdoors on a garden table, natural sunlight, green plants softly blurred behind",
        "on a concrete surface, moody side lighting, dark minimal background",
    ]
    seed  = random.randint(0, 2**32 - 1)
    style = styles[seed % len(styles)]   # deterministic per seed but varies each call

    prompt = (
        f"Professional product photography of a completed handmade DIY upcycling craft: {title}. "
        f"Constructed from {mat_str}. "
        f"The finished object is clean, well-crafted, and {style}. "
        "Shallow depth of field, sharp focus on the object, slightly blurred background. "
        "Photorealistic, 4K, high detail, no text, no watermark, "
        "no hands, no people, single object centered in frame."
    )

    negative_prompt = (
        "blurry, low quality, cartoon, illustration, painting, sketch, "
        "text, watermark, logo, hands, people, multiple objects, cluttered background, "
        "dark, overexposed, distorted, ugly, deformed"
    )

    try:
        resp = requests.post(
            HF_IMG_GEN_URL,
            headers={
                "Authorization": HF_HEADERS["Authorization"],
                "Content-Type":  "application/json",
            },
            json={
                "inputs": prompt,
                "parameters": {
                    "negative_prompt":     negative_prompt,
                    "num_inference_steps": 35,
                    "guidance_scale":      7.5,
                    "width":               768,
                    "height":              768,
                    "seed":                seed,   # different seed = different image every time
                }
            },
            timeout=HF_IMG_GEN_TIMEOUT,
        )
        resp.raise_for_status()
        image_b64 = base64.b64encode(resp.content).decode("utf-8")
        mime      = resp.headers.get("content-type", "image/jpeg")
        return jsonify({"image_b64": image_b64, "mime": mime})
    except Exception as e:
        return jsonify({"error": f"Image generation failed: {e}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
