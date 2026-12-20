"""Build the two versions of the live demo from template.html:
  EP_live_demo.html  one self-contained file (models, weights and synthetic cohorts inside); works offline
  site/index.html    hosted version that loads its scripts and data files from beside it
If phase2_models.json (made by EP_phase2_export_colab.ipynb) sits next to this script, the Step C deep
models are built in as well; otherwise the page can load that file by hand."""
import json, os, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
read = lambda name: open(os.path.join(HERE, name), encoding="utf-8").read()
tpl = read("template.html")
js1, js2 = read("demo_models.js"), read("demo_phase2.js")
assets_txt, p2_txt = read("demo_assets.json"), read("phase2_builtin.json")
models_path = os.path.join(HERE, "phase2_models.json")
models_txt = read("phase2_models.json") if os.path.exists(models_path) else None
for t in (assets_txt, p2_txt, models_txt):
    if t is not None:
        json.loads(t)                                    # must parse
        assert "</script" not in t
assert "</script" not in js1 and "</script" not in js2
mb = f"{len(assets_txt.encode()) / 1048576:.1f}"

FONT = ('<link rel="preconnect" href="https://fonts.googleapis.com">\n'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
        '<link href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&display=swap" rel="stylesheet">')

def build(font, models, assets):
    out = tpl.replace("<!--FONT-->", font).replace("<!--MODELS_JS-->", models).replace("<!--ASSETS-->", assets)
    return out.replace("__ASSET_MB__", mb)

inline_data = (f'<script type="application/json" id="ep-assets">{assets_txt}</script>\n'
               f'<script type="application/json" id="ep-phase2">{p2_txt}</script>')
if models_txt is not None:
    inline_data += f'\n<script type="application/json" id="ep-phase2-models">{models_txt}</script>'
offline = build("", f"<script>\n{js1}\n</script>\n<script>\n{js2}\n</script>", inline_data)
open(os.path.join(HERE, "EP_live_demo.html"), "w", encoding="utf-8").write(offline)

site = os.path.join(HERE, "site")
os.makedirs(site, exist_ok=True)
open(os.path.join(site, "index.html"), "w", encoding="utf-8").write(
    build(FONT, '<script src="demo_models.js"></script>\n<script src="demo_phase2.js"></script>', ""))
for name in ("demo_models.js", "demo_phase2.js", "demo_assets.json", "phase2_builtin.json"):
    shutil.copy(os.path.join(HERE, name), site)
if models_txt is not None:
    shutil.copy(models_path, site)
print("EP_live_demo.html", round(len(offline.encode()) / 1048576, 2), "MB; site/ written",
      "(with Step C deep models)" if models_txt else "(Step C deep models load by hand)")
