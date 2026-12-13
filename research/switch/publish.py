"""Bundle reproducible game records and refresh the course with measured outcomes."""

import argparse
import json
import re
import zipfile
from pathlib import Path

from clausewitz.llm.route_report import read
from research.midgame.games import file
from research.switch.games import OUT, PER, PREVIOUS, panel, path, records, subset
from research.switch.learn import ARMS
from research.switch.score import PLAYERS, cache, calibration


def sources(root):
    for name in ("summary","reference","rules"):
        yield root/f"{name}.json"
    for arm in ARMS:
        for name in ("lock","steps"):
            yield root/arm/f"{name}.json"
    for i,_ in subset():
        yield path(root,i)
    for t in panel():
        yield file(root,t)
    for arm in PLAYERS:
        yield cache(root,arm,"calibration")
        for cell in range(len(panel())//PER):
            yield cache(root,arm,cell)


def payload(root,previous):
    # Chosen during the first campaign to illustrate why a lead can change signs.
    k,t,row,q,a = next(r for r in records(root,previous,0) if r[0]==63)
    if len(q)!=32 or t["seed"]!=70003001:
        raise ValueError("Different course example")
    obs,_ = calibration(root,previous)
    summary = read(root/"summary.json")
    test = summary["test"]
    return dict(trials=q.tolist(),fresh=a.tolist(),
                precision=read(root/"preference"/"lock.json")["precision"],
                rules=read(root/"rules.json"),calibration=len(obs),
                audit=summary["audit"],test={k:test[k] for k in
                ("stats","actions","sample","pairs","eligible","relevant","evaluated")})


def publish(root,previous,page,output,archive):
    data = json.dumps(payload(root,previous),separators=(",",":"),allow_nan=False)
    text,n = re.subn(r"^const study=.*?;$","const study="+data+";",page.read_text(),flags=re.M)
    if n!=1:
        raise ValueError("Missing course data slot")
    output.write_text(text)
    if archive:
        with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as z:
            for f in sources(root):
                z.write(f,Path("switch")/f.relative_to(root))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=OUT)
    cli.add_argument("--previous",type=Path,default=PREVIOUS)
    cli.add_argument("--page",type=Path,default=Path("docs/learn.html"))
    cli.add_argument("--output",type=Path,default=Path("docs/learn.html"))
    cli.add_argument("--archive",type=Path)
    args = cli.parse_args()
    publish(args.root,args.previous,args.page,args.output,args.archive)
