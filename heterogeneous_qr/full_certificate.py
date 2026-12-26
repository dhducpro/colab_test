"""Certify the saved SLSQP allocations without rerunning the benchmark."""
import argparse, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from benchmark import generate
from certify import certify, rational_feasible, interval_payoff, q

def run_one(task):
    source, out, sec, eps=task
    r=json.loads(Path(source).read_text()); name=r["instance"]
    target=Path(out)/"runs"/f"{name}.json"
    if target.exists():return name
    base={k:r[k] for k in ("instance","m","T","spread","budget","seed")}
    if r.get("value") is None or not r.get("allocation"):
        row=dict(**base,status="missing_incumbent")
    else:
        I=generate(r["m"],r["T"],r["spread"],r["budget"],r["seed"])
        x=np.array(r["allocation"],dtype=float)
        initial_lb=interval_payoff(rational_feasible(x,I),I)
        ans=certify(I,x,sec,eps)
        gap=100*(ans["ub"]-initial_lb)/ans["ub"]
        row=dict(**base,slsqp_value=r["value"],slsqp_lb=initial_lb,slsqp_gap_pct=gap,
                 slsqp_certified=q(initial_lb)>=(1-q(eps))*q(ans["ub"]),**ans)
    tmp=target.with_suffix(".tmp");tmp.write_text(json.dumps(row,allow_nan=False));tmp.replace(target)
    return name

def summary(out):
    rows=[json.loads(p.read_text()) for p in (out/"runs").glob("*.json")]
    if not rows:return
    df=pd.DataFrame(rows);df.to_csv(out/"certificates.csv",index=False)
    df.groupby(["status"]).size().rename("count").reset_index().to_csv(out/"status_counts.csv",index=False)
    if "slsqp_gap_pct" in df:
        inside=df[~df.status.isin(["outside_class","map_unavailable","missing_incumbent"])].copy()
        if len(inside):
            inside.groupby(["m","T","spread"]).agg(n=("instance","count"),certified_slsqp=("slsqp_certified","sum"),
              avg_slsqp_gap_pct=("slsqp_gap_pct","mean"),max_slsqp_gap_pct=("slsqp_gap_pct","max"),
              avg_hybrid_gap_pct=("gap_pct","mean"),mean_seconds=("seconds","mean")).reset_index().to_csv(out/"summary.csv",index=False)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--source",required=True);ap.add_argument("--output",required=True)
    ap.add_argument("--seconds",type=float,default=120.);ap.add_argument("--eps",type=float,default=.001);ap.add_argument("--workers",type=int,default=4)
    args=ap.parse_args();src=Path(args.source);out=Path(args.output);(out/"runs").mkdir(parents=True,exist_ok=True)
    config=json.loads((src/"config.json").read_text())
    if config.get("version")!="qr_full_v1":raise SystemExit("Expected QR benchmark v1; do not certify a mismatched instance generator.")
    fs=sorted((src/"runs").glob("*__SLSQP.json"))
    if len(fs)!=360:raise SystemExit(f"Expected 360 SLSQP checkpoints, found {len(fs)}.")
    settings=json.dumps(dict(source=str(src.resolve()),version="qr_certificate_v1",seconds=args.seconds,eps=args.eps),sort_keys=True,indent=2)
    cfg=out/"config.json"
    if cfg.exists() and cfg.read_text()!=settings:raise SystemExit("Changed certificate settings; choose a new output folder.")
    cfg.write_text(settings)
    tasks=[(str(p),str(out),args.seconds,args.eps) for p in fs if not (out/"runs"/(p.name.replace("__SLSQP",""))).exists()]
    print(f"Certification: {len(tasks)}/360 remaining; no SLSQP solves; eps={args.eps}; workers={args.workers}",flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,f in enumerate(as_completed([pool.submit(run_one,z) for z in tasks]),1):
            print(f"[{i}/{len(tasks)}] {f.result()}",flush=True)
            if i%10==0:summary(out)
    summary(out)
if __name__=="__main__":main()
