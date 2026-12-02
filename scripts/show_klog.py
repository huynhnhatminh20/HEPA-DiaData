"""Tom tat log kaggle kernel (JSON-lines) de doc nhanh."""
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else (
    r"C:\Users\ASUS\HEPA\kaggle_kernel\output\hepa-pilota-cgm.log"
)
text = open(path, encoding="utf-8").read().strip()
try:
    recs = json.loads(text)
except json.JSONDecodeError:
    recs = []
    for line in text.splitlines():
        line = line.strip().rstrip(",").lstrip(",")
        if not line or line in "[]":
            continue
        recs.append(json.loads(line))
print("n_records=", len(recs))
for r in recs:
    d = r.get("data", "")
    t = r.get("time", 0)
    if r.get("stream_name") == "stdout" and d.strip():
        print(f"[{t:8.1f}s OUT] {d[:300]}".replace("\n", " | "))
    elif "Traceback" in d or "Error" in d or "error" in d or "assert" in d:
        print(f"[{t:8.1f}s ERR] {d[:300]}".replace("\n", " | "))
