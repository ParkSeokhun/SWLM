"""Resource guard for a shared GPU server (thresholds below were set for 2x96GB GPUs, 125GB RAM; adjust them).

In-process checks (call guard.check() inside every long loop):
  * GPU temperature: refuse to start above START_MAX_TEMP; pause while above PAUSE_TEMP until RESUME_TEMP.
  * GPU memory: torch allocator capped at MEM_FRACTION of the card; start only if MIN_FREE_MB is free.
  * Host RAM: abort (MemoryError) if this process's RSS exceeds RSS_CAP_GB; pause while the system's
    MemAvailable is below MIN_AVAIL_GB (other users), resume above MIN_AVAIL_GB + 5.
A separate watchdog.sh kills the job from outside if these limits are badly exceeded (last line of defence).
"""
import os, subprocess, time

os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
START_MAX_TEMP = 75    # C
PAUSE_TEMP = 80        # C (was 83; tightened 2026-11-25)
RESUME_TEMP = 70       # C
MIN_FREE_MB = 40_000   # free GPU memory needed to start a job
MEM_FRACTION = 0.45    # torch allocator cap (~43 GB of 96 GB)
RSS_CAP_GB = 28        # this process's host RAM cap
MIN_AVAIL_GB = 12      # pause if the whole server has less than this available
_last = [0.0]


def gpu_stats():
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,temperature.gpu,memory.total,memory.used',
                          '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
    return [tuple(int(v) for v in l.split(',')) for l in out.strip().splitlines()]  # (idx, temp, total, used)


def pick_gpu():
    """Coolest GPU with enough free memory, or None."""
    c = [(t, i) for i, t, tot, used in gpu_stats() if t <= START_MAX_TEMP and tot - used >= MIN_FREE_MB]
    return min(c)[1] if c else None


def _meminfo():
    m = {}
    for l in open('/proc/meminfo'):
        k, v = l.split(':'); m[k] = int(v.split()[0]) / 2 ** 20  # GB
    return m


def rss_gb():
    for l in open('/proc/self/status'):
        if l.startswith('VmRSS'):
            return int(l.split()[1]) / 2 ** 20
    return 0.


def visible_index():
    v = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
    return int(v) if v.isdigit() else 0


def setup():
    """Wait for a safe GPU (if none was assigned), then cap the torch allocator."""
    if 'CUDA_VISIBLE_DEVICES' not in os.environ:
        while (g := pick_gpu()) is None:
            print('[guard] no safe GPU - waiting', flush=True); time.sleep(60)
        os.environ['CUDA_VISIBLE_DEVICES'] = str(g)
    i = visible_index()
    while True:
        _, t, tot, used = gpu_stats()[i]
        if t <= START_MAX_TEMP and tot - used >= MIN_FREE_MB:
            break
        print(f'[guard] GPU{i} temp {t}C free {tot - used}MiB - waiting', flush=True); time.sleep(60)
    import torch
    torch.cuda.set_per_process_memory_fraction(MEM_FRACTION, 0)
    torch.set_num_threads(8)
    print(f'[guard] using GPU{i}, allocator cap {MEM_FRACTION:.0%}, RSS cap {RSS_CAP_GB} GB', flush=True)


def check(every=10.0):
    """Cheap enough to call in every loop iteration: real checks at most once per `every` seconds."""
    now = time.time()
    if now - _last[0] < every:
        return
    _last[0] = now
    r = rss_gb()
    if r > RSS_CAP_GB:
        raise MemoryError(f'[guard] RSS {r:.1f} GB > cap {RSS_CAP_GB} GB - aborting to protect the server')
    while _meminfo()['MemAvailable'] < MIN_AVAIL_GB:
        print(f"[guard] server RAM low ({_meminfo()['MemAvailable']:.1f} GB available) - pausing", flush=True)
        time.sleep(30)
        if _meminfo()['MemAvailable'] > MIN_AVAIL_GB + 5:
            break
    i = visible_index()
    t = gpu_stats()[i][1]
    if t > PAUSE_TEMP:
        print(f'[guard] GPU{i} at {t}C - pausing until {RESUME_TEMP}C', flush=True)
        while gpu_stats()[i][1] > RESUME_TEMP:
            time.sleep(20)


def status():
    import torch
    i = visible_index(); _, t, tot, used = gpu_stats()[i]
    return (f'GPU{i} {t}C, card used {used / 1024:.1f}/{tot / 1024:.0f} GB, torch peak '
            f'{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB, RSS {rss_gb():.1f} GB, '
            f"server avail {_meminfo()['MemAvailable']:.0f} GB")
