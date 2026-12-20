"""Run jobs one at a time on ONE GPU (shared server), each under watchdog.sh.
usage: python scripts/jobqueue.py jobs/JOBFILE   (run from the repository root)   (one line per job = arguments to run_llm.py; '#' comments ok)
Finished jobs are recorded in JOBFILE.done so the queue can be restarted safely; a job is retried once."""
import os, subprocess, sys, time
import guard

HERE = os.path.dirname(os.path.abspath(__file__))

jobfile = sys.argv[1]
donefile = jobfile + '.done'
os.makedirs('logs', exist_ok=True)
PY = sys.executable  # python of the current environment


def pending():
    done = set(open(donefile).read().splitlines()) if os.path.exists(donefile) else set()
    return [l.strip() for l in open(jobfile) if l.strip() and not l.startswith('#') and l.strip() not in done]


while (jobs := pending()):
    job = jobs[0]
    for attempt in range(2):
        while (g := guard.pick_gpu()) is None:
            print('[queue] no safe GPU - waiting', flush=True); time.sleep(60)
        name = job.replace('--', '').replace(' ', '_').replace('+', 'p').replace(':', '').replace('/', '-')[:150]
        log = f'logs/{name}.log'
        print(f'[queue] {time.strftime("%F %T")} GPU{g}: {job}', flush=True)
        with open(log, 'a') as f:
            p = subprocess.Popen(f'exec {PY} {os.path.join(HERE, "run_llm.py")} {job}', shell=True, stdout=f, stderr=subprocess.STDOUT,
                                 env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g), 'TOKENIZERS_PARALLELISM': 'false',
                                      'OMP_NUM_THREADS': '8'})
            wd = subprocess.Popen(['bash', os.path.join(HERE, 'watchdog.sh'), str(p.pid), str(g), log])
            rc = p.wait(); wd.wait()
        if rc == 0:
            break
        print(f'[queue] FAIL rc={rc} ({log})', flush=True)
        time.sleep(120)
    with open(donefile, 'a') as f:
        f.write(job + '\n')
    time.sleep(60)  # cool-down between jobs
print('[queue] all done', flush=True)
