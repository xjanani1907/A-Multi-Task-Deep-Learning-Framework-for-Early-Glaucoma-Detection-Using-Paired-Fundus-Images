# ================= DEMO SERVER: our trained model as a small web API (Kaggle + ngrok) =================
# The web page (demo/index.html on your laptop) sends a photo here and shows the answer.
# Run AFTER Steps 0-14 in the same Kaggle session: it uses the saved main model, the Platt calibration,
# the screening threshold and the refer-if-unsure cut-off from Step 11. Nothing is trained or changed.
# Needs: Kaggle "Internet" ON + a Kaggle secret called NGROK_AUTH_TOKEN (free account at ngrok.com).
import subprocess, sys, threading, base64, tempfile
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "flask", "flask-cors", "pyngrok"], check=True)
from flask import Flask, request, jsonify
from flask_cors import CORS
from pyngrok import ngrok, conf
from werkzeug.serving import make_server
from kaggle_secrets import UserSecretsClient

if "DEMO_SERVER" in globals():                     # re-running this cell: stop the old server first
    try: DEMO_SERVER.shutdown(); DEMO_SERVER.server_close()
    except Exception: pass
    try: ngrok.kill()
    except Exception: pass

core = BinoNet().to(DEV); core.load_state_dict(get_ckpt("binocular", "best.pt")["model"]); core.eval()
THR_SCREEN = float(THR["95SP"])                    # screening threshold (95% specificity, fixed on validation)
REFER_CUT = float(REF["cutoff"])                   # refer-if-unsure cut-off on the disagreement head (Step 11)
assert not REF["method"].startswith("MC"), "Step 11 chose the disagreement head; this server expects that"
LOCK = threading.Lock()                            # one photo at a time on the GPU
SIGN_TEXT = {"ANRS": "Thin rim - top", "ANRI": "Thin rim - bottom", "RNFLDS": "Nerve-fibre loss - top",
             "RNFLDI": "Nerve-fibre loss - bottom", "BCLVS": "Bared vessel - top", "BCLVI": "Bared vessel - bottom",
             "NVT": "Vessels shifted to nose side", "DH": "Disc bleed", "LD": "Laminar dots", "LC": "Large cup"}

def crop_black_border(img, thr=10):
    """Same as Step 5: cut away the black border and pad to a square."""
    mask = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > thr
    r = np.where(mask.mean(1) > 0.01)[0]; c = np.where(mask.mean(0) > 0.01)[0]
    if len(r) == 0 or len(c) == 0: raise ValueError("the photo is completely black")
    crop = img[r[0]:r[-1] + 1, c[0]:c[-1] + 1]; h, w = crop.shape[:2]; s = max(h, w)
    sq = np.zeros((s, s, 3), np.uint8); sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = crop
    return sq

def decode(data_url):
    raw = base64.b64decode(data_url.split(",", 1)[-1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise ValueError("could not read the image file")
    return img

def to_data_url(img_bgr, q=90):
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()

def prepare(img_bgr):
    """Step 5 + Step 7 preprocessing: crop, 512x512, JPEG q95, then green channel + CLAHE (load_eye)."""
    sq = crop_black_border(img_bgr)
    out = cv2.resize(sq, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA if sq.shape[0] >= IMG_SIZE else cv2.INTER_CUBIC)
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False).name
    cv2.imwrite(tmp, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return load_eye(tmp), out

def analyse(img_a, img_b=None, age=None):
    A, colour = prepare(img_a)
    has_f = img_b is not None
    B = prepare(img_b)[0] if has_f else torch.zeros_like(A)
    a = torch.tensor([[0.0, 1.0]]) if age is None else torch.tensor([[(age - AGE_MEAN) / AGE_STD, 0.0]])
    store = {}
    def hook(m, inp, out): out.retain_grad(); store["a"] = out
    with LOCK:
        h = core.bb.bn2.register_forward_hook(hook)      # Grad-CAM layer, same as Step 14
        try:
            core.zero_grad(set_to_none=True)
            with torch.enable_grad():
                r, s, d = core(prep(A[None], DEV), prep(B[None], DEV), torch.tensor([float(has_f)]).to(DEV), a.to(DEV))
                r[0].float().backward()
        finally:
            h.remove()
        act, g = store["a"][0].float(), store["a"].grad[0].float()     # row 0 = this eye
        cam = F.relu((g.mean((1, 2))[:, None, None] * act).sum(0)).detach().cpu().numpy()
        z, sg, dz = r[0].float().item(), torch.sigmoid(s[0].detach().float()).cpu().numpy(), d[0].float().item()
    cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE)); cam = cam / (cam.max() + 1e-8)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(colour, 0.6, heat, 0.4, 0)
    model_view = cv2.cvtColor(A[0].numpy(), cv2.COLOR_GRAY2BGR)       # what the network actually sees
    risk = float(platt(np.array([z]), A_P, B_P)[0])
    unsure_score = float(sigmoid(np.array([dz]))[0])
    return {"risk": risk, "threshold": THR_SCREEN, "refer": risk >= THR_SCREEN,
            "unsure_score": unsure_score, "unsure_cutoff": REFER_CUT, "unsure": unsure_score >= REFER_CUT,
            "signs": [{"code": f, "label": SIGN_TEXT[f], "probability": float(p)} for f, p in zip(FEATS, sg)],
            "gradcam": to_data_url(overlay), "model_view": to_data_url(model_view),
            "used_fellow": has_f, "age_used": age}

# A few REAL test-set pairs (both eyes of one person) for the "try an example" buttons
rng_demo = np.random.default_rng(7)
te_pair = te_df.reset_index(drop=True); okf = (te_pair["fellow_path"] != "").to_numpy()
pick_demo = lambda m, k: [int(i) for i in rng_demo.choice(np.where(m & okf)[0], k, replace=False)]
DEMO_IDX = (pick_demo((yt == 1) & (pt >= THR_SCREEN), 2) + pick_demo((yt == 1) & (pt < THR_SCREEN), 1)
            + pick_demo(yt == 0, 2))
def sample_case(i):
    row = te_pair.iloc[i]; age = row["age_clean"]
    return {"id": row["Eye ID"], "truth": "glaucoma" if yt[i] == 1 else "healthy",
            "age": None if pd.isna(age) else int(round(age)),
            "primary": to_data_url(cv2.imread(row["path"])), "fellow": to_data_url(cv2.imread(row["fellow_path"]))}
SAMPLES = [sample_case(i) for i in DEMO_IDX]

app = Flask(__name__)
CORS(app)                                         # the page runs on your laptop, a different origin
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024

@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": "EfficientNet-B0, two eyes, JustRAIGS", "threshold": THR_SCREEN})

@app.get("/samples")
def samples():
    return jsonify(SAMPLES)

@app.post("/predict")
def predict():
    try:
        data = request.get_json(force=True)
        age = data.get("age")
        res = analyse(decode(data["image_a"]), decode(data["image_b"]) if data.get("image_b") else None,
                      None if age in (None, "") else float(age))
        return jsonify(res)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

DEMO_SERVER = make_server("0.0.0.0", 5000, app, threaded=True)
threading.Thread(target=DEMO_SERVER.serve_forever, daemon=True).start()
conf.get_default().auth_token = UserSecretsClient().get_secret("NGROK_AUTH_TOKEN")   # given to ngrok directly (works on re-runs too)
PUBLIC_URL = ngrok.connect(5000, "http").public_url
print("=" * 70)
print("DEMO SERVER IS RUNNING. Paste this link into the web page:")
print("   ", PUBLIC_URL)
print("Keep this Kaggle session open during the demo. To stop: run  DEMO_SERVER.shutdown(); ngrok.kill()")
print("=" * 70)
