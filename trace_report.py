"""Generate the public trace tables and figure without accessing scan data."""
import argparse
from collections import Counter
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent/"evidence"
LABELS = {"default":"Overlay default", "wide":"Overlay wide", "guard":"Native guard",
          "union":"Combined", "window":"Window only", "default_buffer":"Default, buffered",
          "wide_buffer":"Wide, buffered", "union_buffer":"Combined, buffered",
          "both":"Intersection", "wide_union":"Wide plus guard", "switch":"Scan switch"}


def total(items):
    out = Counter()
    for item in items:
        out.update(item)
    return out


def by_method(rows):
    return {k: total(r["methods"][k] for r in rows) for k in rows[0]["methods"]}


def table(actual, controls, audit, margins, boundary, lengths):
    lines = ["# Complete native profiles", "",
             "PHerc.1667 · EduceLab-Scrolls · [Methods, limitations and commands](../PROFILES.md)", "",
             "Each profile has nine ordered slots. Each slot must have an active 8 × 8 XY tile at its sampled Z. "
             "The control rows additionally require exact agreement with the hidden nine CT bytes. "
             "A separate distinct count requires nine different native voxels.", ""]
    for title, rows, metric in [
            ("Actual gaps", actual["rows"], "complete"),
            ("New intact rows, exact profiles", controls["rows"], "full_correct")]:
        for direction in ("axial", "normal"):
            lines += [f"## {title} · {direction}", "",
                      "| Segment | µm | Z | Requested | Window | Default | Wide | Guard | Combined |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            selected = []
            for r in rows:
                result = r["results"][direction+"_all"]
                selected.append(result)
                entries = [f"{result['methods'][k][metric]:,}" for k in ("window","default","wide","guard","union")]
                lines.append(f"| {r['segment']} | {int(r['scan'])/100} | {r['z']} | {result['sites']:,} | "
                             + " | ".join(entries)+" |")
            m = by_method(selected)
            lines += [f"| Total | | | {sum(r['sites'] for r in selected):,} | "
                      + " | ".join(f"{m[k][metric]:,}" for k in ("window","default","wide","guard","union"))+" |", ""]
            if direction == "normal":
                lines += ["Complete profiles reaching nine distinct voxels were " +
                          ", ".join(f"{LABELS[k].lower()} {m[k]['nine_distinct']:,}"
                                    for k in ("window","default","wide","guard","union"))+".", ""]
    lines += ["## Axial density-selected subset in the actual gaps", "",
              "| Segment | Sites | Default | Wide | Guard | Combined |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in actual["rows"]:
        v = r["results"]["axial_dense"]
        lines.append(f"| {r['segment']} | {v['sites']:,} | " +
                     " | ".join(f"{v['methods'][k]['complete']:,}" for k in ("default","wide","guard","union"))+" |")
    lines += ["", "## Supported length on the six ordered rows", "",
              "Sum distances between consecutive native sites where both endpoint profiles pass. "
              "No bridging across missing positions or across segments. Repeated coordinates can count on more than one trace. "
              "This measures sampled path length, without inferring unique material or area.", "",
              "| Direction | Guard (mm) | Default (mm) | Both (mm) | Combined (mm) | Extra vs default (mm) |",
              "|---|---:|---:|---:|---:|---:|"]
    for direction in ("axial", "normal"):
        v = lengths["totals"][direction]["complete"]
        lines.append(f"| {direction} | "+" | ".join(f"{v[k]:.3f}" for k in (
            "guard","default","intersection","union","union_minus_default"))+" |")
    trials = []
    for which, title in (("margins","Original 80 margin columns"),("confirm","Original 30 confirmation columns")):
        rows = [r for r in audit["blocks"] if r["trial"] == which]
        trials.append((title, rows, sum(r["counts"]["positives"] for r in rows)))
    for data, title in ((margins,"Eight new columns"), (boundary,"Six supplemental boundary columns")):
        rows = [d for b in data["blocks"] for d in b["details"]]
        trials.append((title, rows, sum(r["positives"] for r in rows)))
    for title, rows, positives in trials:
        m = by_method(rows)
        if "switch" not in m:
            m["switch"] = total(r["methods"]["default" if r["scan"]=="791" else "guard"] for r in rows)
        lines += ["", f"## {title}", "", f"{positives:,} reference positives. Buffered support uses preview planes "
                  "two additional bins away from the gap. A wrong addition is a supplied positive unlike the reference. "
                  "False tiles are active where the reference is entirely empty.", "",
                  "| Rule | Correct positives | Retained | Wrong additions | False tiles |",
                  "|---|---:|---:|---:|---:|"]
        for k, t in m.items():
            lines.append(f"| {LABELS[k]} | {t['exact']:,} | {t['exact']/positives:.2%} | "
                         f"{t['incorrect']:,} | {t['false_tiles']:,} |")
        if "profile_targets" in rows[0]:
            lines += ["", "Axial windows by preselected column role. The denominator counts complete reference profiles. "
                      "False completions count incomplete reference profiles called complete.", "",
                      "| Role | Complete reference / all | Method | Exact complete | False complete | Wrong additions | False tiles |",
                      "|---|---:|---|---:|---:|---:|---:|"]
            for role in ("inner", "outer"):
                subset = [r for r in rows if r["role"] == role]
                target = sum(r["profile_targets"] for r in subset)
                sites = sum(r["profile_sites"] for r in subset)
                for k,t in by_method(subset).items():
                    lines.append(f"| {role} | {target:,} / {sites:,} | {LABELS[k]} | {t['profile_exact']:,} "
                                 f"| {t['profile_false_complete']:,} | {t['incorrect']:,} | {t['false_tiles']:,} |")
    return "\n".join(lines)+"\n"


def chart(actual, controls, audit, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    dark, muted, teal, rust = "#132e40", "#455f70", "#007463", "#ae4523"
    fig = plt.figure(figsize=(12, 7.6), facecolor="white")
    ax = fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,1200), ylim=(760,0))
    ax.axis("off")

    def label(x,y,s,size=12,c=dark,bold=False,ha="left"):
        ax.text(x,y,s,fontsize=size,color=c,ha=ha,va="center",weight="bold" if bold else "normal")

    label(45,40,"PHerc.1667   /   Native surface sampling   /   EduceLab-Scrolls",12,teal,True)
    label(45,88,"Where did the extra profiles come from?",23,dark,True)
    sites = sum(r["results"]["axial_all"]["sites"] for r in actual["rows"])
    label(45,131,f"Complete nine-slice axial profiles at all {sites:,} ordered sites in six published traces",13,muted)
    label(45,187,"Segment",12,dark,True)
    for x, title in zip((338,472,610,726,863,1144),("Sites","Default","Wide","Guard","Combined","Gain vs default")):
        label(x,187,title,12,dark,True,"right")
    for i,r in enumerate(actual["rows"]):
        v = r["results"]["axial_all"]
        d,w,g,u = [v["methods"][k]["complete"] for k in ("default","wide","guard","union")]
        gain = u-d
        y = 223+i*38
        if gain:
            ax.add_patch(Rectangle((30,y-18),1140,36,color="#e6f5f0",ec="none"))
        label(45,y,r["segment"],12,teal if gain else dark,bool(gain))
        for x, value in zip((338,472,610,726,863),(v["sites"],d,w,g,u)):
            label(x,y,f"{value:,}",12,dark,bool(gain),"right")
        if gain:
            ax.add_patch(Rectangle((910,y-5),128,10,color=teal,ec="none"))
        label(1144,y,f"+{gain:,}" if gain else "0",12,teal if gain else muted,bool(gain),"right")
    ax.plot([45,1144],[450,450],color="#c6d4dd",lw=1)
    label(45,485,"All traces",14,dark,True)
    all_rows = by_method([r["results"]["axial_all"] for r in actual["rows"]])
    label(338,485,f"{sites:,}",14,dark,True,"right")
    for x,k in zip((472,610,726,863),("default","wide","guard","union")):
        label(x,485,f"{all_rows[k]['complete']:,}",14,dark,True,"right")
    label(1144,485,f"+{all_rows['union']['complete']-all_rows['default']['complete']:,}",14,teal,True,"right")
    label(45,536,f"Windowing the original supplied {all_rows['window']['complete']:,} profiles without checking the exterior mask.",11.5,muted)
    label(45,593,"Held-out intact rows",14,dark,True)
    label(624,593,"110 prior test columns",14,dark,True)
    c = by_method([r["results"]["axial_all"] for r in controls["rows"]])
    m = by_method(audit["blocks"])
    label(45,633,f"{c['union']['full_correct']:,} exact profiles",18,teal,True)
    label(624,633,f"{m['union']['incorrect']:,} vs {m['wide']['incorrect']:,} wrong additions",18,rust,True)
    label(45,673,f"Wide {c['wide']['full_correct']:,} · Default {c['default']['full_correct']:,}",11.5)
    label(624,673,f"Combined vs wide · Default {m['default']['incorrect']:,}",11.5)
    label(45,723,"Same two 2023 scans   ·   The real gaps have no reference mask   ·   Aggregate counts only",11,muted)
    fig.savefig(out,dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=HERE)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    docs = [json.loads((args.input/(name+".json")).read_text(encoding="utf-8"))
            for name in ("all-traces","all-controls","overlay","fresh-margin","boundary","trace_length")]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"profiles.md").write_text(table(*docs),encoding="utf-8")
    chart(*docs[:3], args.out/"profiles.png")


if __name__ == "__main__":
    main()
