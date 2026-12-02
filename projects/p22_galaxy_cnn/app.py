"""Tiny Flask gallery of the CNN's conv-layer activations. Run train.py first.

Run: python -m projects.p22_galaxy_cnn.app   then open http://127.0.0.1:5000
"""

from __future__ import annotations

from pathlib import Path

from flask import Flask, render_template_string

STATIC = Path(__file__).parent / "static"
app = Flask(__name__, static_folder=str(STATIC))

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Galaxy CNN activations</title>
<style>
body { font-family: system-ui, sans-serif; margin: 2rem; background: #f6f8fa; color: #24292f; }
.card { background: #fff; border: 1px solid #d0d7de; border-radius: 8px; padding: 1rem; margin-bottom: 1rem; }
img { max-height: 160px; margin-right: .5rem; border: 1px solid #d0d7de; border-radius: 4px; }
</style></head><body>
<h1>Galaxy CNN: what each conv layer responds to</h1>
{% if not samples %}<p>No images yet. Run <code>python -m projects.p22_galaxy_cnn.train</code> first.</p>{% endif %}
{% for s in samples %}<div class="card"><h3>Test galaxy {{ s.idx }}</h3>
<img src="/static/images/{{ s.image }}" alt="galaxy {{ s.idx }}">
{% for c in s.convs %}<img src="/static/images/{{ c }}" alt="conv layer {{ loop.index }}">{% endfor %}
</div>{% endfor %}
</body></html>"""


@app.route("/")
def gallery():
    images = STATIC / "images"
    samples = []
    for img in sorted(images.glob("galaxy_[0-9].png")) if images.exists() else []:
        idx = img.stem.split("_")[1]
        convs = sorted(p.name for p in images.glob(f"galaxy_{idx}_conv*.png"))
        samples.append({"idx": idx, "image": img.name, "convs": convs})
    return render_template_string(PAGE, samples=samples)


if __name__ == "__main__":
    app.run(debug=False, port=5000)
