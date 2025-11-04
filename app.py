# app.py
from flask import Flask, request, render_template_string, redirect, url_for
import pandas as pd
import pdfplumber
import spacy
import re
from difflib import get_close_matches
import io

# ---------- CONFIG ----------
DATASET = "skills_dataset.csv"
MODEL = "en_core_web_sm"
PORT = 5000
# ----------------------------

app = Flask(__name__)
nlp = spacy.load(MODEL)
df = pd.read_csv(DATASET)

HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Resume Skill Analyzer</title>
  <style>
    body{font-family: Inter, Arial; background:#f6f8fa; color:#222; padding:30px;}
    .card{max-width:900px;margin:0 auto;background:#fff;border-radius:8px;padding:20px;
          box-shadow:0 6px 18px rgba(0,0,0,0.06);}
    h1{margin:0 0 8px;font-size:22px}
    .row{display:flex;gap:12px}
    textarea{width:100%;height:140px;padding:12px;border:1px solid #ddd;border-radius:6px}
    input[type=file]{padding:8px 0}
    .btn{background:#2563eb;color:#fff;padding:10px 14px;border-radius:6px;text-decoration:none;border:none;cursor:pointer}
    .out{margin-top:18px;padding:14px;background:#f8fafc;border-radius:6px;border:1px solid #e6eefc}
    .tag{display:inline-block;background:#eef2ff;color:#1e3a8a;padding:6px 8px;margin:4px;border-radius:999px;font-size:13px}
    .meta{color:#555;font-size:14px;margin-bottom:8px}
    .footer{font-size:13px;color:#666;margin-top:14px}
    label{font-weight:600}
    .col{flex:1}
  </style>
</head>
<body>
  <div class="card">
    <h1>Resume Skill Analyzer & Career Recommender</h1>
    <p class="meta">Upload a <strong>.pdf</strong> or <strong>.txt</strong> resume, or paste resume text below. Uses spaCy NER + fuzzy matching to map skills → roles.</p>
    <form method="post" enctype="multipart/form-data" action="{{ url_for('analyze') }}">
      <div class="row">
        <div class="col">
          <label>Upload file (.pdf, .txt)</label><br>
          <input type="file" name="resume_file" accept=".pdf,.txt">
        </div>
        <div class="col">
          <label>Or paste resume text</label><br>
          <textarea name="resume_text" placeholder="Paste resume text here...">{{ pasted or '' }}</textarea>
        </div>
      </div>
      <div style="margin-top:12px">
        <button class="btn" type="submit">Analyze Resume</button>
      </div>
    </form>

    {% if result %}
    <div class="out">
      <div><strong>Extracted Skills:</strong></div>
      {% if result.extracted %}{% for s in result.extracted %}<span class="tag">{{ s }}</span>{% endfor %}{% else %}<div>No skills found.</div>{% endif %}
      <hr>
      <div><strong>Matching Job Roles:</strong></div>
      {% if result.roles %}{% for r in result.roles %}<span class="tag">{{ r }}</span>{% endfor %}{% else %}<div>—</div>{% endif %}
      <hr>
      <div><strong>Next Skills to Learn:</strong></div>
      {% if result.next_skills %}{% for n in result.next_skills %}<span class="tag">{{ n }}</span>{% endfor %}{% else %}<div>—</div>{% endif %}
      <hr>
      <div><strong>Future Roles:</strong></div>
      {% if result.next_roles %}{% for f in result.next_roles %}<span class="tag">{{ f }}</span>{% endfor %}{% else %}<div>—</div>{% endif %}
    </div>
    {% endif %}

    
</body>
</html>
"""

def read_resume_file(file_storage):
    name = file_storage.filename.lower()
    data = file_storage.read()
    if name.endswith('.pdf'):
        text = []
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for p in pdf.pages:
                t = p.extract_text()
                if t:
                    text.append(t)
        return "\n".join(text)
    elif name.endswith('.txt'):
        try:
            return data.decode('utf-8', errors='ignore')
        except:
            return data.decode('latin-1', errors='ignore')
    return ""

def preprocess_text(text):
    # simple cleanup
    return re.sub(r'\s+', ' ', text).strip()

def extract_skills(text):
    doc = nlp(text)
    ents = [ent.text.strip() for ent in doc.ents if ent.label_ in ("ORG","PRODUCT","SKILL","WORK_OF_ART","NORP")]
    tokens = [t.text for t in doc if t.is_alpha and not t.is_stop and len(t.text) > 1]
    cand = list(dict.fromkeys(ents + tokens))  # preserves order, dedup
    cleaned = []
    for k in cand:
        k2 = re.sub(r"[^A-Za-z0-9+#\. ]", "", k).strip().lower()
        if k2 and len(k2) > 1:
            cleaned.append(k2)
    return cleaned

def match_skills(extracted):
    matched = []
    dataset_skills = df["skill"].str.lower().tolist()
    for skill in extracted:
        if skill in dataset_skills:
            matched += df[df["skill"].str.lower() == skill].to_dict('records')
        else:
            close = get_close_matches(skill, dataset_skills, cutoff=0.8)
            if close:
                matched += df[df["skill"].str.lower().isin(close)].to_dict('records')
    return matched

def aggregate(matches):
    if not matches:
        return {"extracted": [], "roles": [], "next_skills": [], "next_roles": []}
    extracted = sorted({m['skill'] for m in matches})
    roles = sorted({r.strip() for m in matches for r in str(m.get('job_roles','')).split(',') if r.strip()})
    next_sk = sorted({s.strip() for m in matches for s in str(m.get('next_skills','')).split(',') if s.strip()})
    next_roles = sorted({r.strip() for m in matches for r in str(m.get('next_roles','')).split(',') if r.strip()})
    return {"extracted": extracted, "roles": roles, "next_skills": next_sk, "next_roles": next_roles}

@app.route('/', methods=['GET'])
def index():
    return render_template_string(HTML, result=None, pasted="")

@app.route('/', methods=['POST'])
def analyze():
    pasted = request.form.get('resume_text', '').strip()
    file = request.files.get('resume_file')
    text = ""
    if file and file.filename:
        text = read_resume_file(file)
    if not text and pasted:
        text = pasted
    if not text:
        return redirect(url_for('index'))
    text = preprocess_text(text)
    extracted = extract_skills(text)
    matches = match_skills(extracted)
    result = aggregate(matches)
    return render_template_string(HTML, result=result, pasted=pasted)

if __name__ == "__main__":
    print(f"Starting Resume Analyzer at http://127.0.0.1:{PORT}")
    app.run(port=PORT, debug=False)
