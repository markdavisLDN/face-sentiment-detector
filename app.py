from flask import Flask, render_template
import os
import sys
import ssl
import urllib.request

# Fix macOS SSL cert issue for model downloads
ssl_ctx = ssl.create_default_context()
ssl_ctx.check_hostname = False
ssl_ctx.verify_mode = ssl.CERT_NONE

app = Flask(__name__)

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "models")
MODEL_BASE_URL = "https://raw.githubusercontent.com/justadudewhohacks/face-api.js/master/weights/"

MODEL_FILES = [
    "tiny_face_detector_model-weights_manifest.json",
    "tiny_face_detector_model-shard1",
    "face_landmark_68_tiny_model-weights_manifest.json",
    "face_landmark_68_tiny_model-shard1",
    "face_expression_model-weights_manifest.json",
    "face_expression_model-shard1",
]


def download_models():
    os.makedirs(MODELS_DIR, exist_ok=True)
    all_present = all(
        os.path.exists(os.path.join(MODELS_DIR, f)) for f in MODEL_FILES
    )
    if all_present:
        print("  ✓ All models already cached.")
        return

    print("  Downloading face-api.js models (one-time setup)...")
    for filename in MODEL_FILES:
        filepath = os.path.join(MODELS_DIR, filename)
        if not os.path.exists(filepath):
            print(f"  → {filename}")
            try:
                req = urllib.request.urlopen(MODEL_BASE_URL + filename, context=ssl_ctx)
                with open(filepath, "wb") as f:
                    f.write(req.read())
                print(f"  ✓ {filename}")
            except Exception as e:
                print(f"  ✗ Failed: {filename} ({e})", file=sys.stderr)
                print("  Models will load from CDN as fallback.", file=sys.stderr)


@app.route("/")
def index():
    return render_template("index.html")


if __name__ == "__main__":
    print("=" * 52)
    print("  🎭  Face Sentiment Detector")
    print("=" * 52)
    print()
    print("Checking models...")
    download_models()
    print()
    print("  → Open  http://localhost:8080  in your browser")
    print("  → Press Ctrl+C to stop")
    print()
    port = int(os.environ.get("PORT", 8080))
    host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    app.run(debug=False, host=host, port=port)
