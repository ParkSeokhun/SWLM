#!/bin/bash
# External last-line-of-defence watchdog for one job PID (in addition to the in-process guard.py checks).
# Kills the job (SIGTERM, then SIGKILL) if: its RSS > RSS_KILL_GB, server MemAvailable < AVAIL_KILL_GB,
# or its GPU stays above TEMP_KILL C for 3 consecutive checks. Logs a status line every minute.
# usage: watchdog.sh PID GPU_INDEX LOGFILE
PID=$1; GPU=$2; LOG=$3
RSS_KILL_GB=34; AVAIL_KILL_GB=6; TEMP_KILL=87
hot=0; n=0
while kill -0 "$PID" 2>/dev/null; do
  rss_kb=$(awk '/VmRSS/{print $2}' /proc/$PID/status 2>/dev/null || echo 0)
  rss=$((rss_kb / 1048576))
  avail=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1048576 ))
  read temp used <<<"$(nvidia-smi -i "$GPU" --query-gpu=temperature.gpu,memory.used --format=csv,noheader,nounits | tr -d ',')"
  reason=""
  [ "$rss" -gt "$RSS_KILL_GB" ] && reason="RSS ${rss}GB > ${RSS_KILL_GB}GB"
  [ "$avail" -lt "$AVAIL_KILL_GB" ] && reason="server MemAvailable ${avail}GB < ${AVAIL_KILL_GB}GB"
  if [ "$temp" -gt "$TEMP_KILL" ]; then hot=$((hot + 1)); else hot=0; fi
  [ "$hot" -ge 3 ] && reason="GPU${GPU} ${temp}C > ${TEMP_KILL}C for 3 checks"
  if [ -n "$reason" ]; then
    echo "$(date '+%F %T') [watchdog] KILL pid $PID: $reason" >> "$LOG"
    kill -TERM "$PID"; sleep 20; kill -KILL "$PID" 2>/dev/null
    exit 1
  fi
  n=$((n + 1))
  [ $((n % 4)) -eq 0 ] && echo "$(date '+%F %T') [watchdog] pid $PID rss ${rss}GB avail ${avail}GB GPU${GPU} ${temp}C ${used}MiB" >> "$LOG"
  sleep 15
done
