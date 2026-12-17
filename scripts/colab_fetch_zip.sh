#!/bin/bash
# Retry the single-archive competition download until Kaggle's rate limit clears.
cd /content/zip
start=$(date +%s)
for i in $(seq 1 30); do
  echo "$(date +%T) attempt $i" >> /content/zip.log
  if kaggle competitions download -c pixels-to-prognosis -p /content/zip >> /content/zip.log 2>&1 \
     && ls /content/zip/*.zip >/dev/null 2>&1; then
    echo "$(date +%T) DOWNLOAD_OK elapsed=$(( $(date +%s) - start ))s" >> /content/zip.log
    exit 0
  fi
  rm -f /content/zip/*.zip.part 2>/dev/null
  sleep 180
done
echo "$(date +%T) DOWNLOAD_GAVE_UP" >> /content/zip.log
