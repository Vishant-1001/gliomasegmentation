"""Remote preflight: record hardware/software facts to /content/final_submission/hardware_report.json."""
import json, os, platform, shutil, subprocess, sys, time, urllib.request

os.makedirs("/content/final_submission", exist_ok=True)
r = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
try:
    import torch
    r["torch"] = torch.__version__
    r["cuda_available"] = torch.cuda.is_available()
    r["gpu_count"] = torch.cuda.device_count()
    r["gpus"] = [{"name": torch.cuda.get_device_name(i),
                  "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 2)}
                 for i in range(torch.cuda.device_count())]
except Exception as e:
    r["torch_error"] = repr(e)
r["python"] = sys.version.split()[0]
r["platform"] = platform.platform()
r["cpu_cores"] = os.cpu_count()
with open("/proc/meminfo") as f:
    r["ram_gb"] = round(int(f.readline().split()[1]) / 1e6, 2)
du = shutil.disk_usage("/content")
r["disk_total_gb"], r["disk_free_gb"] = round(du.total / 1e9, 1), round(du.free / 1e9, 1)
try:
    urllib.request.urlopen("https://www.kaggle.com", timeout=10)
    r["internet"] = True
except Exception as e:
    r["internet"] = repr(e)
r["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                  "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
json.dump(r, open("/content/final_submission/hardware_report.json", "w"), indent=2)
print(json.dumps(r, indent=2))
