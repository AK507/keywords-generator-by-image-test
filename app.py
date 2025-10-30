import os, io, json, csv, re
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
from openai import OpenAI
import pandas as pd

# ---------- Config ----------
UPLOAD_DIR = "uploads"
ALLOWED_IMAGE_EXT = {"jpg","jpeg","png","webp"}
MODEL = "gpt-4o-mini"

os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

# ---------- Helpers ----------
def is_image(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_IMAGE_EXT

SCHEMA = {
    "category": "string, broad type, eg shirt, shoes, sofa, mixer",
    "subcategory": "string, eg polo, sneaker, 3 seater sofa, saucepan",
    "gender": "string, one of men, women, unisex, kids if applicable else unknown",
    "colors": "array of up to 3 common color words, lowercase",
    "hex_colors": "array of up to 3 hex values if confidently visible else empty",
    "pattern": "string, eg solid, striped, checked, floral, graphic, textured, quilted, unknown",
    "material": "string, eg cotton, leather, denim, wood, steel, ceramic, unknown",
    "fit_or_style": "string, eg slim, regular, oversized, athletic, modern, classic, unknown",
    "attributes": "array of extra attributes, eg sleeve length, neckline, heel type, capacity",
    "brand_logo_present": "boolean",
    "occasion_or_room": "string, eg casual, formal, outdoor, bedroom, kitchen, living, travel, unknown",
    "season": "string, eg summer, winter, all season, unknown",
    "confidence": "number from 0 to 1 for the whole prediction"
}

SYSTEM_PROMPT = (
    "You analyze product images and return compact JSON only. "
    "Be specific, avoid marketing, never include sentences, only JSON. "
    "Infer tags only from visible cues. If uncertain, use 'unknown'. "
    "Return keys exactly as in the provided schema."
)

def vision_prompt(schema_hint: str|None=None):
    base = (
        "Extract product tags from the image. "
        "Use this JSON schema:\n"
        + json.dumps(SCHEMA, indent=2)
        + "\nRules: lowercase simple words, arrays when asked, do not invent brand names, "
          "guess hex colors only if clear. Output JSON only."
    )
    if schema_hint and schema_hint.strip():
        base += f"\nAdditional instructions from user:\n{schema_hint.strip()}"
    return base

def call_openai_image(api_key: str, image_url: str|None, image_path: str|None, user_prompt: str|None):
    client = OpenAI(api_key=api_key)

    content = [{"type": "text", "text": vision_prompt(user_prompt)}]
    if image_url:
        content.append({"type": "image_url", "image_url": {"url": image_url}})
    else:
        # embed local image as base64 by supplying bytes via the new file uploads API is preferred,
        # but chat.completions accepts data URLs as well. For simplicity we send as b64 data URL.
        import base64
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        data_url = f"data:image/{image_path.rsplit('.',1)[-1]};base64,{b64}"
        content.append({"type": "image_url", "image_url": {"url": data_url}})

    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        temperature=0.1,
        max_tokens=400
    )
    raw = resp.choices[0].message.content.strip()
    return parse_json_safely(raw)

def parse_json_safely(text: str):
    # Try direct JSON
    try:
        return json.loads(text)
    except Exception:
        pass
    # Try to extract {...} block
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    # Fallback minimal object
    return {
        "category":"unknown","subcategory":"unknown","gender":"unknown",
        "colors":[],"hex_colors":[],"pattern":"unknown","material":"unknown",
        "fit_or_style":"unknown","attributes":[],"brand_logo_present":False,
        "occasion_or_room":"unknown","season":"unknown","confidence":0.0,
        "_raw": text
    }

def normalize_record(rec: dict):
    # Ensure all keys exist and types are sane
    out = {}
    out["category"] = str(rec.get("category","unknown")).lower()
    out["subcategory"] = str(rec.get("subcategory","unknown")).lower()
    out["gender"] = str(rec.get("gender","unknown")).lower()
    out["colors"] = list(rec.get("colors",[]))[:3]
    out["hex_colors"] = list(rec.get("hex_colors",[]))[:3]
    out["pattern"] = str(rec.get("pattern","unknown")).lower()
    out["material"] = str(rec.get("material","unknown")).lower()
    out["fit_or_style"] = str(rec.get("fit_or_style","unknown")).lower()
    out["attributes"] = list(rec.get("attributes",[]))
    out["brand_logo_present"] = bool(rec.get("brand_logo_present", False))
    out["occasion_or_room"] = str(rec.get("occasion_or_room","unknown")).lower()
    out["season"] = str(rec.get("season","unknown")).lower()
    try:
        out["confidence"] = float(rec.get("confidence", 0.0))
    except Exception:
        out["confidence"] = 0.0
    if "_raw" in rec:
        out["_raw"] = rec["_raw"]
    return out

# ---------- Routes ----------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    api_key = request.form.get("api_key","").strip()
    schema_hint = request.form.get("schema_hint","")
    image_url = request.form.get("image_url","").strip()

    if not api_key:
        return jsonify({"error":"OpenAI API key required"}), 400

    local_path = None
    if "image_file" in request.files and request.files["image_file"].filename:
        f = request.files["image_file"]
        if not is_image(f.filename):
            return jsonify({"error":"Unsupported image type"}), 400
        fname = datetime.now().strftime("%Y%m%d%H%M%S_") + secure_filename(f.filename)
        local_path = os.path.join(UPLOAD_DIR, fname)
        f.save(local_path)
    elif not image_url:
        return jsonify({"error":"Provide an image file or an image URL"}), 400

    try:
        rec = call_openai_image(api_key, image_url if not local_path else None, local_path, schema_hint)
        rec = normalize_record(rec)
        return jsonify({"result": rec})
    finally:
        if local_path and os.path.exists(local_path):
            try: os.remove(local_path)
            except Exception: pass

@app.route("/analyze_csv", methods=["POST"])
def analyze_csv():
    """
    Upload a CSV with a column named image_url.
    Optional passthrough columns will be kept.
    """
    api_key = request.form.get("api_key","").strip()
    schema_hint = request.form.get("schema_hint","")

    if not api_key:
        return jsonify({"error":"OpenAI API key required"}), 400

    if "csv_file" not in request.files or request.files["csv_file"].filename == "":
        return jsonify({"error":"CSV file is required"}), 400

    try:
        df = pd.read_csv(request.files["csv_file"])
    except Exception as e:
        return jsonify({"error": f"Failed to read CSV, {e}"}), 400

    if "image_url" not in df.columns:
        return jsonify({"error":"CSV must have an image_url column"}), 400

    rows = []
    for _, row in df.iterrows():
        url = str(row.get("image_url","")).strip()
        if not url:
            rows.append({**row.to_dict(), "_error":"missing image_url"})
            continue
        try:
            rec = call_openai_image(api_key, url, None, schema_hint)
            rec = normalize_record(rec)
            out = {**row.to_dict(), **rec}
            rows.append(out)
        except Exception as e:
            rows.append({**row.to_dict(), "_error": str(e)})

    out_df = pd.DataFrame(rows)

    # return as downloadable CSV
    bio = io.BytesIO()
    out_df.to_csv(bio, index=False)
    bio.seek(0)
    download_name = f"image_tags_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return send_file(bio, mimetype="text/csv", as_attachment=True, download_name=download_name)

# ---------- Bootstrap minimal UI ----------
TEMPLATE_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Image Tagger</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font-family:system-ui,-apple-system,Segoe UI,Roboto; background:#f6f7fb; margin:0; padding:24px;}
.container{max-width:980px; margin:0 auto; background:#fff; border-radius:16px; padding:24px; box-shadow:0 8px 30px rgba(0,0,0,0.06);}
h1{font-size:22px; margin:0 0 12px 0}
.grid{display:grid; grid-template-columns:1fr; gap:16px}
.row{display:grid; grid-template-columns:repeat(auto-fit, minmax(260px,1fr)); gap:16px}
label{font-weight:600; font-size:14px; margin-bottom:6px; display:block}
input[type=password], input[type=text], textarea{
  width:100%; padding:10px 12px; border:1px solid #e5e7eb; border-radius:8px; font-size:14px; background:#fff;
}
textarea{min-height:96px; resize:vertical}
.card{border:1px solid #eef0f4; border-radius:12px; padding:16px}
button{background:#111827; color:#fff; border:0; padding:10px 16px; border-radius:8px; cursor:pointer; font-weight:600}
.small{color:#6b7280; font-size:12px}
pre{white-space:pre-wrap; word-break:break-word; background:#0b1220; color:#d1e7ff; padding:12px; border-radius:8px; font-size:12px}
.output{background:#0b1220; color:#d1e7ff; padding:12px; border-radius:8px; font-family:ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas; font-size:12px}
hr{border:0; border-top:1px solid #f0f2f7; margin:16px 0}
</style>
</head>
<body>
<div class="container">
  <h1>Image Tagger</h1>
  <p class="small">Analyze a product image and get clean JSON tags. Works with single images or a CSV of image URLs.</p>

  <div class="row">
    <div class="card">
      <label>OpenAI API Key</label>
      <input id="apiKey" type="password" placeholder="sk-...">
      <p class="small">Key is used only in this session</p>
    </div>

    <div class="card">
      <label>Optional instructions to guide the schema</label>
      <textarea id="schemaHint" placeholder="For furniture, add seat capacity and upholstery in attributes. For apparel, include sleeve length and neckline."></textarea>
    </div>
  </div>

  <hr>

  <div class="row">
    <div class="card">
      <label>Analyze one image</label>
      <input id="imageUrl" type="text" placeholder="https://example.com/image.jpg">
      <p style="text-align:center; margin:8px 0">or</p>
      <input id="imageFile" type="file" accept=".jpg,.jpeg,.png,.webp">
      <div style="margin-top:12px">
        <button onclick="analyzeOne()">Analyze</button>
      </div>
      <div id="oneOut" style="margin-top:12px; display:none">
        <div class="output" id="oneJson"></div>
      </div>
    </div>

    <div class="card">
      <label>Batch via CSV</label>
      <input id="csvFile" type="file" accept=".csv">
      <p class="small">CSV must contain a column named <b>image_url</b></p>
      <div style="margin-top:12px">
        <button onclick="analyzeCsv()">Process CSV</button>
      </div>
      <div id="batchOut" style="margin-top:12px; display:none">
        <div class="small">Your file will download automatically once complete</div>
      </div>
    </div>
  </div>
</div>

<script>
async function analyzeOne(){
  const apiKey = document.getElementById('apiKey').value.trim();
  const schemaHint = document.getElementById('schemaHint').value.trim();
  const imageUrl = document.getElementById('imageUrl').value.trim();
  const imageFile = document.getElementById('imageFile').files[0];

  if(!apiKey){ alert('Enter API key'); return; }
  if(!imageUrl && !imageFile){ alert('Add an image URL or choose a file'); return; }

  const fd = new FormData();
  fd.append('api_key', apiKey);
  fd.append('schema_hint', schemaHint);
  if(imageUrl) fd.append('image_url', imageUrl);
  if(imageFile) fd.append('image_file', imageFile);

  const res = await fetch('/analyze', { method:'POST', body: fd });
  const data = await res.json();
  const outDiv = document.getElementById('oneOut');
  const pre = document.getElementById('oneJson');
  outDiv.style.display = 'block';
  pre.textContent = JSON.stringify(data, null, 2);
}

async function analyzeCsv(){
  const apiKey = document.getElementById('apiKey').value.trim();
  const schemaHint = document.getElementById('schemaHint').value.trim();
  const csvFile = document.getElementById('csvFile').files[0];
  if(!apiKey){ alert('Enter API key'); return; }
  if(!csvFile){ alert('Choose a CSV'); return; }

  const fd = new FormData();
  fd.append('api_key', apiKey);
  fd.append('schema_hint', schemaHint);
  fd.append('csv_file', csvFile);

  const res = await fetch('/analyze_csv', { method:'POST', body: fd });
  if(res.ok){
    // trigger download
    const blob = await res.blob();
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = 'image_tags.csv';
    document.body.appendChild(a); a.click();
    a.remove(); window.URL.revokeObjectURL(url);
    document.getElementById('batchOut').style.display = 'block';
  }else{
    const data = await res.json();
    alert(data.error || 'Failed to process CSV');
  }
}
</script>
</body>
</html>
"""

def ensure_template():
    os.makedirs("templates", exist_ok=True)
    path = os.path.join("templates", "index.html")
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(TEMPLATE_HTML)

# create the template once on import
ensure_template()

if __name__ == "__main__":
    ensure_template()
    print("Starting Image Tagger on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
