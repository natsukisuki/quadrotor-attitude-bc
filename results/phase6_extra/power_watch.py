"""Temporary power monitor for this run only, never targets other jobs."""
from pathlib import Path
import os,signal,time,datetime
ac=Path("/sys/class/power_supply/ACAD/online")
battery=Path("/sys/class/power_supply/BAT1/capacity")
base=Path.cwd()
pause=set()
def jobs():
    for p in Path('/proc').glob('[0-9]*'):
        try:
            pid=int(p.name)
            if os.getpgid(pid)!=7100: continue
            args=p.joinpath("cmdline").read_bytes().split(b"\x00")
            if b'attitude_learning.finetune' in args and p.joinpath('cwd').resolve()==base:
                yield pid
        except (OSError,ValueError): continue
def resume():
    for pid in pause.intersection(jobs()):
        os.kill(pid,signal.SIGCONT)
    pause.clear()
try:
    while True:
        live=set(jobs())
        if not live: break
        pct=int(battery.read_text())
        plugged=int(ac.read_text())
        if not plugged and pct<=20:
            for pid in live-pause:
                os.kill(pid,signal.SIGSTOP)
                pause.add(pid)
        elif plugged and pause:
            resume()
        print(datetime.datetime.now().isoformat(),pct,plugged,"paused",sorted(pause),flush=True)
        time.sleep(15)
finally:
    resume()
