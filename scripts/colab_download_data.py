"""Download the Kaggle competition data file-by-file straight onto the Colab VM.

Resumable: a file whose local size already matches the listing is skipped.
Writes progress to /content/logs/download.log and a manifest to /content/logs/file_listing.json.
"""
import json, os, shutil, sys, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

COMP = "pixels-to-prognosis"
DEST = "/content/data"
LOG_DIR = "/content/logs"
WORKERS = int(os.environ.get("DL_WORKERS", "8"))
os.makedirs(DEST, exist_ok=True); os.makedirs(LOG_DIR, exist_ok=True)
log_f = open(f"{LOG_DIR}/download.log", "a")
lock = threading.Lock()

def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    with lock:
        print(line, flush=True); log_f.write(line + "\n"); log_f.flush()

from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate()

t0 = time.time()
files, token = [], None
while True:
    res = api.competition_list_files(COMP, page_token=token, page_size=200)
    files += [(f.name, int(f.total_bytes)) for f in res.files]
    token = getattr(res, "next_page_token", None) or None
    if not token:
        break
total = sum(s for _, s in files)
json.dump(files, open(f"{LOG_DIR}/file_listing.json", "w"))
free = shutil.disk_usage("/content").free
log(f"listed {len(files)} files, {total/1e9:.2f} GB; free disk {free/1e9:.1f} GB")
if total * 1.05 + 15e9 > free:
    log("ABORT: insufficient disk for data + 15 GB headroom"); sys.exit(2)

def fetch(name, size):
    out = os.path.join(DEST, name)
    if os.path.exists(out) and os.path.getsize(out) == size:
        return 0
    d = os.path.dirname(out); os.makedirs(d, exist_ok=True)
    tmpdir = os.path.join(DEST, ".tmp", name.replace("/", "_")); os.makedirs(tmpdir, exist_ok=True)
    for attempt in range(12):
        try:
            api.competition_download_file(COMP, name, path=tmpdir, force=True, quiet=True)
            got = [os.path.join(r, x) for r, _, fs in os.walk(tmpdir) for x in fs]
            if len(got) != 1:
                raise RuntimeError(f"unexpected download contents {got}")
            p = got[0]
            if p.endswith(".zip") and not name.endswith(".zip"):
                with zipfile.ZipFile(p) as z:
                    z.extract(z.namelist()[0], tmpdir)
                    extracted = os.path.join(tmpdir, z.namelist()[0])
                os.remove(p); p = extracted
            if os.path.getsize(p) != size:
                raise RuntimeError(f"size {os.path.getsize(p)} != {size}")
            os.replace(p, out)
            shutil.rmtree(tmpdir, ignore_errors=True)
            return size
        except Exception as e:
            log(f"retry {attempt+1} {name}: {e!r}")
            shutil.rmtree(tmpdir, ignore_errors=True); os.makedirs(tmpdir, exist_ok=True)
            time.sleep(min(120, 20 * (attempt + 1)) if "429" in repr(e) else 3 * (attempt + 1))
    raise RuntimeError(f"FAILED {name}")

done_bytes, failed = 0, []
with ThreadPoolExecutor(WORKERS) as ex:
    futs = {ex.submit(fetch, n, s): n for n, s in files}
    for i, fu in enumerate(as_completed(futs), 1):
        try:
            done_bytes += fu.result()
        except Exception as e:
            failed.append(futs[fu]); log(repr(e))
        if i % 50 == 0 or i == len(files):
            el = time.time() - t0
            log(f"{i}/{len(files)} files, {done_bytes/1e9:.2f} GB new, {el/60:.1f} min, "
                f"{done_bytes/1e6/max(el,1):.0f} MB/s")
shutil.rmtree(os.path.join(DEST, ".tmp"), ignore_errors=True)
log(f"DONE failed={len(failed)} elapsed_min={(time.time()-t0)/60:.1f}")
json.dump({"failed": failed, "elapsed_s": time.time() - t0, "total_bytes": total},
          open(f"{LOG_DIR}/download_summary.json", "w"))
