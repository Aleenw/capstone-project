"""Builds TAKWEEN_Graph_V5_Local.ipynb from the Kaggle notebook: Kaggle paths -> local folders,
no pip installs (the .venv has them), and the PaddleOCR-in-a-child-process patch for macOS."""
import json, sys
src, dst, root = sys.argv[1], sys.argv[2], sys.argv[3]
nb = json.load(open(src))
def sub(s):
    return s.replace("/kaggle/input", f"{root}/input").replace("/kaggle/working", f"{root}/working")
for c in nb["cells"]:
    c["source"] = sub("".join(c["source"]))
    if c["cell_type"] == "code": c["outputs"] = []
    if c["cell_type"] == "code":
        c["execution_count"] = None
# cell 1: skip installs, only report versions
c1 = nb["cells"][1]["source"]
c1 = c1.replace('for pkg in ["ultralytics", "xgboost", "ortools", "torch_geometric", "paddleocr"]:\n    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], capture_output=True, text=True)\n    print(pkg, "installed" if r.returncode == 0 else "NOT installed: " + r.stderr.strip()[-200:])\n',
                "# LOCAL: packages are already installed in .venv; no pip here.\n")
c1 = c1.replace('"paddleocr", "tensorflow"]:', '"paddleocr"]:  # LOCAL: tensorflow not imported here (it cannot share a process with paddle on macOS)')
c1 = c1.replace('cuda available:", torch.cuda.is_available())', 'cuda:", torch.cuda.is_available(), "mps:", torch.backends.mps.is_available())')
nb["cells"][1]["source"] = c1
# cell 2: after syncing, patch the working copy so PaddleOCR runs in a child process
patch = f'''
# LOCAL MAC PATCH (working copy only, the original package is untouched): same PaddleOCR call, own process.
tp = dst / "integration" / "takween_pipeline.py"
code = tp.read_text()
old = """    from paddleocr import PaddleOCR
    ocr = PaddleOCR(lang="en", device="cpu", enable_mkldnn=False,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=False)
    rgb = cv2.cvtColor(model_img, cv2.COLOR_GRAY2BGR)
    for result in ocr.predict(rgb):
        items.extend(parse_ocr_result(result))
"""
new = """    # LOCAL MAC PATCH: PaddleOCR and TensorFlow cannot share a process on macOS; same call in a child process.
    import subprocess, tempfile
    with tempfile.TemporaryDirectory() as td:
        ip, op = os.path.join(td, "sheet.png"), os.path.join(td, "items.json")
        cv2.imwrite(ip, model_img)
        subprocess.run([sys.executable, "{root}/ocr_child.py", ip, op], check=True)
        items.extend(json.load(open(op)))
"""
if old in code:
    tp.write_text(code.replace(old, new)); print("OCR child-process patch applied")
else:
    assert "LOCAL MAC PATCH" in code, "takween_pipeline.run_ocr changed; patch not applied"
    print("OCR patch already present")
'''
nb["cells"][2]["source"] += "\n" + patch
# cell 8: preflight search roots point to the local folders
nb["cells"][8]["source"] = nb["cells"][8]["source"].replace(
    'cfg["paths"]["output_dir"]', f'cfg["paths"]["roots"] = ["{root}/input", "{root}/working"]  # LOCAL\ncfg["paths"]["output_dir"]', 1)
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
json.dump(nb, open(dst, "w"), indent=1)
print("wrote", dst)
