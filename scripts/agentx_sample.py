"""Sample one replay process without polling the HTTP generation slot."""
import argparse
import json
import os
from pathlib import Path
import re
import time


def read_mapping(path):
    return {line.split()[0].rstrip(':'):int(line.split()[1]) for line in
            path.read_text().splitlines() if len(line.split())>=2 and line.split()[1].isnumeric()}


def sample(pid, log, state):
    root=Path('/proc')/str(pid)
    fields=(root/'stat').read_text().rsplit(')',1)[1].split()
    ticks=os.sysconf('SC_CLK_TCK')
    s=read_mapping(root/'status')
    io=read_mapping(root/'io')
    cgroup=Path('/sys/fs/cgroup')
    memory=read_mapping(cgroup/'memory.stat')
    events=read_mapping(cgroup/'memory.events')
    for line in log:
        mx=re.search(r'S4 index (\d+) gpu=(\d+) q=(\d+) nk=(\d+) stride=(\d+)',line)
        if mx:
            state.update(zip(('indices','device','queries','keys','stride'),map(int,mx.groups())))
        mx=re.search(r'S4 split (\d+) calls, (\d+) slots, (\d+) loaded, routed (\d+) / (\d+) / (\d+)',line)
        if mx:
            state.update(zip(('ops','slots','loaded','gpu_rows','eligible','total_rows'),map(int,mx.groups())))
        mx=re.search(r'task (\d+).*prompt processing, n_tokens =\s*(\d+).*t =\s*([\d.]+) s',line)
        if mx:
            state.update(task=int(mx[1]),prompt=int(mx[2]),prompt_s=float(mx[3]))
    return dict(age_s=round(float(Path('/proc/uptime').read_text().split()[0])-int(fields[19])/ticks,3),
                cpu_s=(int(fields[11])+int(fields[12]))/ticks,
                faults=int(fields[9]),reads=io['read_bytes'],rss_kib=s.get('VmRSS'),
                rss_anon_kib=s.get('RssAnon'),anon=memory['anon'],file=memory['file'],
                oom=events.get('oom_kill'),**state)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pid',required=True,type=int)
    p.add_argument('--log',required=True,type=Path)
    p.add_argument('--result',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--interval',type=float,default=20)
    a=p.parse_args()
    if a.interval<1:
        p.error('use a sampling interval of at least one second')
    root=Path('/proc')/str(a.pid)
    if (root/'exe').resolve().name!='llama-server':
        raise ValueError('check server identity')
    stamp=(root/'stat').read_text().rsplit(')',1)[1].split()[19]
    os.umask(0o077)
    state={}
    with a.log.open() as stream, a.out.open('x') as data:
        while root.exists():
            if (root/'stat').read_text().rsplit(')',1)[1].split()[19]!=stamp:
                raise ValueError('process has changed')
            done=a.result.exists() and len(a.result.read_text().splitlines())>=3
            row=sample(a.pid,stream,state)
            data.write(json.dumps(row,separators=(',',':'))+'\n')
            data.flush()
            if done or row['age_s']>72000:
                break
            time.sleep(a.interval)


if __name__=='__main__':
    main()
