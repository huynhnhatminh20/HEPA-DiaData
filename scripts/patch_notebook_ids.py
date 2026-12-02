import json
import uuid

p = r"C:\Users\ASUS\HEPA\notebooks\pilotA_cgm_kaggle.ipynb"
nb = json.load(open(p, encoding="utf-8"))
for c in nb["cells"]:
    c["id"] = uuid.uuid4().hex[:8]
# fix cell setup: thay pip install -e bang sys.path (kernel dang chay khong
# nap .pth moi -> ModuleNotFoundError). Kaggle image da co torch/sklearn/pandas.
for c in nb["cells"]:
    src = "".join(c.get("source", []))
    if "pip install -q -e" in src:
        c["source"] = [
            "!git clone -q https://github.com/Forgis-Labs/HEPA.git /kaggle/working/HEPA/HEPA-repo\n",
            "import sys\n",
            "sys.path.insert(0, '/kaggle/working/HEPA/HEPA-repo')\n",
            "import hepa\n",
            "print('hepa OK:', hepa.__file__)\n",
            "%env HEPA_PROJECT_ROOT=/kaggle/working/HEPA",
        ]
        print("patched cell id=", c["id"])
json.dump(nb, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("cells=", len(nb["cells"]), "all_have_id=", all("id" in c for c in nb["cells"]))
