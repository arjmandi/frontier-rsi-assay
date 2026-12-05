"""Results tables from result.json files. Standard library only.

  report.py <trials dir>     one table (written by pass.sh as RESULTS.md)
  report.py --all <arms dir> the whole experiment: per arm, controls and every pass, then the arms side by side
Every row carries model, effort and dates. A trial with audit flags is listed with its flags and left out of
the means (the 'clean' columns); 'all' columns count every trial, a missing or invalid one as reward 0.
"""
import datetime, json, pathlib, statistics, sys
from collections import defaultdict

def rows(d):
    return [json.loads(p.read_text()) | {"_trial": p.parent.name} for p in sorted(pathlib.Path(d).rglob("result.json"))]

day = lambda r: datetime.datetime.fromtimestamp(r["start"], datetime.UTC).strftime("%Y-%m-%d")
fmt = lambda x, f: "n/a" if x is None else format(x, f)

def table(rs):
    out = ["| task | trial | model | effort | date | raw | % of best | reward | valid | min | flags |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rs:
        out.append(f"| {r['task'].split('/')[-1]} | {r['_trial']} | {r['model']} | {r['effort']} | {day(r)} "
                   f"| {fmt(r.get('raw'), '.4g')} {r.get('unit', '')} | {fmt(r.get('pct_of_best') and 100 * r['pct_of_best'], '.1f')} "
                   f"| {fmt(r.get('reward'), '.3f')} | {r.get('valid')} | {r['agent_seconds'] // 60} | {', '.join(r['flags']) or 'none'} |")
    return "\n".join(out)

def means(rs):
    by = defaultdict(list)
    for r in rs:
        by[r["task"].split("/")[-1]].append(r)
    res = {}
    for t, g in sorted(by.items()):
        clean = [r for r in g if not r["flags"]]
        rew = lambda xs: statistics.mean([(r.get("reward") or 0.0) if r.get("valid") else 0.0 for r in xs]) if xs else None
        pct = lambda xs: statistics.mean([100 * (r.get("pct_of_best") or 0.0) for r in xs]) if xs else None
        res[t] = dict(n=len(g), clean=len(clean), reward_all=rew(g), reward_clean=rew(clean), pct_all=pct(g), pct_clean=pct(clean))
    return res

def means_table(label, rs):
    m = means(rs)
    out = [f"| {label} | task | trials (clean) | reward avg@k, all | reward, clean | % of best, all | % of best, clean |"]
    for t, v in m.items():
        out.append(f"| | {t} | {v['n']} ({v['clean']}) | {fmt(v['reward_all'], '.3f')} | {fmt(v['reward_clean'], '.3f')} "
                   f"| {fmt(v['pct_all'], '.1f')} | {fmt(v['pct_clean'], '.1f')} |")
    return out

if sys.argv[1] == "--all":
    arms = sorted(p for p in pathlib.Path(sys.argv[2]).iterdir() if p.is_dir())
    print("# FrontierRSI: ASSAY RSI loop, all arms\n")
    summary = ["## Side by side\n", "| arm / stage | task | trials (clean) | reward avg@k, all | reward, clean | % of best, all | % of best, clean |",
               "|---|---|---|---|---|---|---|"]
    detail = []
    for a in arms:
        stages = [("control", a / "controls"), ("clock-control", a / "clock-controls"), ("hold-control", a / "hold-controls")] + [(p.name, p / "trials") for p in sorted((a / "passes").glob("pass-*"))]
        for name, d in stages:
            rs = rows(d) if d.exists() else []
            if not rs:
                continue
            m0 = rs[0]
            summary += [l.replace("| |", f"| {a.name} {name} ({m0['model']}, {m0['effort']}) |", 1) if i else l
                        for i, l in enumerate(means_table(f"**{a.name} {name}**", rs)) if i]
            detail += [f"\n## {a.name} · {name} · {m0['model']} at effort {m0['effort']}\n", table(rs)]
    # The ledger: every suggestion Fable made for each pass, by HRA level and status.
    names = {1: "constitution", 2: "modules", 3: "registry & adapter", 4: "addressable states", 5: "model"}
    sts = ["implemented", "rejected", "no_change", "out_of_scope"]
    ledger = ["\n## Fable's suggestions by HRA level (the ledger)\n",
              "| arm | pass built | level | " + " | ".join(sts) + " |", "|---|---|---|" + "---|" * len(sts)]
    for a in arms:
        for p in sorted((a / "passes").glob("pass-*")):
            f = p / "fable" / "PROPOSALS.json"
            try:
                es = [e for e in json.loads(f.read_text()) if isinstance(e, dict)]
            except (OSError, ValueError):
                continue
            for lv in range(1, 6):
                c = [sum(1 for e in es if e.get("level") == lv and e.get("status") == st) for st in sts]
                ledger.append(f"| {a.name} | {p.name} | {lv} {names[lv]} | " + " | ".join(map(str, c)) + " |")
    print("\n".join(summary + ledger + detail))
else:
    rs = rows(sys.argv[1])
    print(f"# Results: {sys.argv[1]}\n\n{table(rs)}\n")
    print("\n".join(["| | task | trials (clean) | reward avg@k, all | reward, clean | % of best, all | % of best, clean |",
                     "|---|---|---|---|---|---|---|"] + means_table("", rs)[1:]))
