"""Build the comparison figure and tables using scalar totals only."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "evidence"
NAMES = {
    "blank": "Blank target", "native": "Original uint16", "high_byte": "High byte",
    "window": "Window only", "carry": "Previous mask", "intersection": "Tile intersection",
    "local_fit": "Local fit + strict mask", "repair": "Strict repair",
}


def tally(entries):
    total = Counter()
    for entry in entries:
        total.update(entry)
    return total


def div(n, d, pct=False):
    return f"{100*n/d:.2f}%" if d and pct else (f"{n/d:.6f}" if d else "—")


def report(rows, live):
    total = {k: tally(r["methods"][k] for r in rows) for k in NAMES}
    m = total["repair"]
    lines = [
        "# Validation counts", "",
        "EduceLab-Scrolls, PHerc.1667. See [methods and sources](../METHODS.md) for definitions and limits.", "",
        "## Masked slabs held out", "", "The first trial evaluated the original rule (Strict repair) without a neighborhood guard. [Later margin and confirmation tests](replication.md) determine the released rule. The actual gap and surface tables below use the released 128 px guard.", "",
        f"The test contains {m['voxels']:,} voxels, {m['positives']:,} of them nonzero. "
        f"There are {m['true_tiles']:,} valid tiles and {m['tiles']-m['true_tiles']:,} empty tiles. "
        f"The strict rule supplies {m['supported']:,} voxels including windowed zeros. "
        "Full-domain scores count abstentions as zero. Positive MAE uses nonzero target voxels. "
        "The last two columns use only the subset supplied by strict repair.", "",
        "| Method | Nonzero precision | Nonzero recall | False tiles | Missed tiles | Gate error | MAE | Positive MAE | Seam error | Accepted positive MAE | Accepted gate errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, t in total.items():
        tp = t["true_positive"]
        lines.append(f"| {NAMES[k]} | {div(tp,t['predicted'],True)} | {div(tp,t['positives'],True)} "
                     f"| {t['false_tiles']:,} | {t['true_tiles']-t['retained_tiles']:,} "
                     f"| {div(t['gate_errors'],t['voxels'],True)} | {div(t['abs'],t['voxels'])} "
                     f"| {div(t['positive_abs'],t['positives'])} | {div(t['seam_abs'],t['seam_n'])} "
                     f"| {div(t['supported_abs'],t['supported_positive'])} | {t['supported_gate_errors']:,} |")
    lines.extend(["", "## Every hidden slab", "",
                  "Each slab contains four 128 × 128 columns. Byte differences use the strict acceptance region. "
                  "The negative control column shows the smallest mismatch rate among all alternative shifts and axis changes on accepted flanks.", "",
                  "| Scan (µm) | Z start | Depth | Columns accepted | Voxels supplied | Strict byte differences | Fit byte differences | Nonzero recall | False tiles, strict | False tiles, intersection | Negative control |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in rows:
        t = r["methods"]["repair"]
        lines.append(f"| {int(r['scan'])/100} | {r['start']} | {r['width']} | {r['accepted']} "
                     f"| {t['supported']:,} | {t['supported_errors']:,} | {r['methods']['local_fit']['supported_errors']:,} "
                     f"| {div(t['true_positive'],t['positives'],True)} | {t['false_tiles']:,} "
                     f"| {r['methods']['intersection']['false_tiles']:,} | "
                     f"{'—' if r['min_negative'] is None else format(r['min_negative'], '.2%')} |")
    lines.extend(["", "## Actual gaps at the center", "",
                  "Each span is half-open. All offered planes were empty in the masked input. "
                  "A change in the proxy gate between original and repair is a disagreement, with no masked ground truth in these gaps.", "",
                  "| Scan (µm) | Z range | Empty planes | Donor voxels | Nonzero output | Changed flank bytes | Gate disagreements |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for r in live["bands"]:
        for t in r["centers"]:
            lines.append(f"| {int(r['scan'])/100} | {t['start']}–{t['stop']} | {t['blank_planes']} "
                         f"| {t['voxels']:,} | {t['recovered_nonzero']:,} | {t['changed_context']} | {t['gate_disagreement']:,} |")
    lines.extend(["", "## Surface queries", "",
                  "Profile counts require valid aligned tiles in all nine planes. The last column is a separate intensity proxy. "
                  "Real rows have no reference gate. Control rows use intact masked data as the reference.", "",
                  "| Native segment | Test | Z | Selected / available | Masked profiles | Original profiles | Window profiles | Repair profiles | Nonzero centers after repair | Gate errors, original / window / repair |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in live["surfaces"]:
        q = r["counts"]
        g = "—" if r["real"] else f"{q['raw_gate_errors']} / {q['window_gate_errors']} / {q['repair_gate_errors']}"
        lines.append(f"| {r['segment']} | {'Gap' if r['real'] else 'Control'} | {r['z']} "
                     f"| {r['selected']:,} / {r['distinct']:,} | {q['masked_profile']:,} | {q['raw_profile']:,} "
                     f"| {q['window_profile']:,} | {q['repair_profile']:,} | {q['repair_nonzero']:,} | {g} |")
    return "\n".join(lines)+"\n", total


LABELS = {
    "window": "Window only", "carry": "Previous mask", "intersection": "Tile intersection",
    "all_tiles": "All tiles occupied", "equality": "Flanks equal", "erosion8": "Eroded occupancy",
    "strict": "First rule", "partial": "Partial extension", "adjacent_active": "Adjacent active",
    "adjacent_equal": "Adjacent equal", "strict1": "8 px guard", "partial1": "Partial + 8 px",
    "strict8": "64 px guard", "partial8": "Partial + 64 px", "strict16": "128 px guard",
    "partial16": "Partial + 128 px"
}


def summary(rows):
    return (tally(r["counts"] for r in rows),
            {k: tally(r["methods"][k] for r in rows) for k in rows[0]["methods"]})


def replication(experiments):
    lines = ["# Edge checks and confirmation", "",
             "EduceLab-Scrolls · [Protocol and interpretation](../REPLICATION.md). "
             "The crop commands use the 128 px guard. Errors compare supplied bytes only. "
             "Recall counts exact nonzero matches out of all positive targets. "
             "The last column includes omissions as zeros. Full per-column counts are in each linked JSON.", ""]
    for title, filename, rows in experiments:
        n, methods = summary(rows)
        lines.extend([f"## {title}", "", f"[{len(rows)} slabs]({filename}) · "
                      f"{sum(r['columns'] for r in rows)} columns · {n['voxels']:,} voxels · "
                      f"{n['positives']:,} positives · {n['tiles']-n['valid_tiles']:,} empty tiles.", "",
                      f"Direct uint16 gave {n['native_false_tiles']:,} false tiles and "
                      f"{n['native_gate_errors']:,} full-domain threshold differences.", "",
                      "| Method | Supplied | Byte errors | False tiles | Exact positives | Recall | Accepted gate errors | Full gate errors |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for k, t in methods.items():
            lines.append(f"| {LABELS[k]} | {t['supplied']:,} | {t['errors']:,} | {t['false_tiles']:,} | "
                         f"{t['exact_nonzero']:,} | {div(t['exact_nonzero'],n['positives'],True)} | "
                         f"{t['selected_gate_errors']:,} | {t['gate_errors']:,} |")
        if "strict16" in methods:
            lines.extend(["", "| µm | Z start | Depth | Errors, first rule | Errors, 64 px | Errors, 128 px | Supplied, 128 px | Recall, 128 px |",
                          "|---|---:|---:|---:|---:|---:|---:|---:|"])
            for r in rows:
                v = r["methods"]
                t = v["strict16"]
                lines.append(f"| {int(r['scan'])/100} | {r['start']} | {r['depth']} | {v['strict']['errors']:,} | "
                             f"{v['strict8']['errors']:,} | {t['errors']:,} | {t['supplied']:,} | "
                             f"{div(t['exact_nonzero'],r['counts']['positives'],True)} |")
        lines.append("")
    return "\n".join(lines)


def plot(margins, confirm, live, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    dark, muted, green, red = "#142c3b", "#47616e", "#007567", "#bf4c32"
    fig = plt.figure(figsize=(12, 7.4), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1200), ylim=(740, 0))
    ax.axis("off")

    def text(x, y, s, size=12, col=dark, bold=False, align="left"):
        ax.text(x, y, s, fontsize=size, color=col, ha=align, va="center",
                weight="bold" if bold else "normal", family="DejaVu Sans")

    def bar(x, y, f, color, size):
        ax.add_patch(Rectangle((x, y-6), size, 12, color="#e6edef", ec="none"))
        ax.add_patch(Rectangle((x, y-6), size*f, 12, color=color, ec="none"))

    text(47, 40, "PHerc.1667   /   2023 scans   /   7.91 and 3.24 µm", 12, green, True)
    text(47, 89, "How much CT survives the boundary checks?", 22, dark, True)
    text(47, 133, "Bars show nonzero voxels retained. Error counts include every incorrect byte supplied.", 13, muted)
    text(47, 185, "Mask rule", 13, dark, True)
    for x, title in [(330, "80 margin-test columns"), (755, "30 fresh columns")]:
        text(x, 185, title, 13, dark, True)
        text(x+384, 185, "Errors", 11, muted, True, "right")
    for i, k in enumerate(("window", "intersection", "strict", "strict8", "strict16")):
        y = 226+i*46
        if k == "strict16":
            ax.add_patch(Rectangle((27, y-23), 1146, 46, color="#eff8f6", ec="none"))
        text(47, y, LABELS[k], 13, green if k == "strict16" else dark, k == "strict16")
        for x, rows in [(330, margins), (755, confirm)]:
            n, methods = summary(rows)
            t = methods[k]
            recall = t["exact_nonzero"]/n["positives"]
            bar(x, y, recall, green, 163)
            text(x+239, y, f"{recall:.1%}", 11.5, dark, True, "right")
            text(x+384, y, f"{t['errors']:,}", 11.5, red if t["errors"] else dark, True, "right")
    text(47, 470, "The 128 px guard was chosen on the margin test and then checked on six fresh slabs.", 12, muted)
    ax.plot([47, 1150], [505, 505], color="#c8d7dd", lw=1)
    q = tally(r["counts"] for r in live["surfaces"] if r["real"])
    c = tally(r["counts"] for r in live["surfaces"] if not r["real"])
    text(47, 543, "Six published surface traces", 15, dark, True)
    text(47, 590, f"{q['masked_profile']:,} → {q['repair_profile']:,}", 22, green, True)
    text(47, 630, "Valid nine-slice profiles across three real gaps", 12)
    text(47, 658, f"Original and window alone also supplied {q['raw_profile']:,}.", 12, muted)
    text(630, 543, "Intact surface controls", 15, dark, True)
    text(630, 590, f"{c['raw_gate_errors']:,} → {c['repair_gate_errors']:,}", 22, green, True)
    text(630, 630, f"Threshold disagreements at {c['accepted']:,} points", 12)
    text(630, 658, "Original vs. repair at 0.25 · window alone also had 0", 11.5, muted)
    text(47, 708, "EduceLab-Scrolls   ·   Aggregate measurements only   ·   Surface sites selected by local trace density", 10.5, muted)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def strip_http(o):
    if isinstance(o, dict):
        return {k: strip_http(v) for k, v in o.items() if k not in ("http", "extra_http")}
    if isinstance(o, list):
        return [strip_http(v) for v in o]
    return o


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=ROOT)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--check", action="store_true", help="Compare all measured counts against repository")
    args = cli.parse_args()
    blobs = []
    cases = [("Margin test", "margins.json"), ("Fresh confirmation", "confirm.json"),
             ("Short post-hoc stress case", "stress.json"), ("First trial, additional comparisons", "extra.json")]
    for name in ["blind.json", "guarded.json"] + [v for _, v in cases]:
        read = lambda root: json.loads((root/name).read_text(encoding="utf-8"))
        blobs.append(read(args.input))
        if args.check and strip_http(blobs[-1]) != strip_http(read(ROOT)):
            raise SystemExit("Metrics differ in " + name)
    args.out.mkdir(parents=True, exist_ok=True)
    tables, _ = report(*blobs[:2])
    (args.out/"tables.md").write_text(tables, encoding="utf-8")
    trials = [(label, name, rows) for (label, name), rows in zip(cases, blobs[2:], strict=True)]
    (args.out/"replication.md").write_text(replication(trials), encoding="utf-8")
    plot(blobs[2], blobs[3], blobs[1], args.out/"comparison.png")


if __name__ == "__main__":
    main()
