"""Summarise the distributed aggregate tables. No input maps or dependencies needed."""
from json import loads
from pathlib import Path
from statistics import fmean

EVIDENCE = Path(__file__).resolve().parent / "fir_review" / "evidence"
GROUPS = {"841": ("ag896", "ag405", "w00"), "9B": ("nine",), "814": ("814",),
          "500P2": ("500",), "343P IR": ("ir",)}
METHODS = {"Input": "original", "Bounded": "preserve", "Along strokes": "along"}


def summarise():
    scores, spans = {}, {}
    total = 0
    for views in GROUPS.values():
        for view in views:
            if view in scores:
                raise ValueError("Duplicate view")
            scores[view] = loads((EVIDENCE / f"{view}-screen.json").read_text())
            spans[view] = loads((EVIDENCE / f"{view}-audit.json").read_text())["spans"]
            support = set()
            for method in METHODS.values():
                row, shape = scores[view][method], spans[view][method]
                support.add((row["ink"], row["blank"], row["area"]["20"]["pixels"],
                             shape["ink"], shape["gaps"]))
                if not 0 <= shape["bridged"] <= shape["visible_flanks"] <= shape["gaps"]:
                    raise ValueError(f"Inconsistent gap counts for {view}")
            if len(support) != 1:
                raise ValueError(f"Unmatched comparison in {view}")
            ink, blank, selected, _, _ = support.pop()
            if selected != (ink + blank) // 5:
                raise ValueError(f"Review area changed for {view}")
            total += ink + blank

    def recall(method, views, metric="recall"):
        return fmean(scores[v][method]["curve"]["0.005"][metric] for v in views)

    print(f"{total:,} labelled sites, {len(scores)} views, {len(GROUPS)} manuscripts")
    print("Recall at 0.5% false positives on labelled blanks")
    print(f"{'Manuscript':14}" + "".join(f"{m:>16}" for m in METHODS))
    for name, views in GROUPS.items():
        print(f"{name:14}" + "".join(f"{recall(k, views):16.2%}" for k in METHODS.values()))
    for title, metric in (("Mean", "recall"), ("Whole cutoff", "whole")):
        avgs = [fmean(recall(k, views, metric) for views in GROUPS.values())
                for k in METHODS.values()]
        print(f"{title:14}" + "".join(f"{v:16.2%}" for v in avgs))
    print("Short runs pooled over views at a separate 20% review area")
    print(f"{'Method':14} {'Complete ink':>14} {'Missed ink':>14} {'Bridged / flanked':>20}")
    for name, method in METHODS.items():
        def count(field):
            return sum(row[method][field] for row in spans.values())
        ratio = f"{count('bridged'):g} / {count('visible_flanks'):g}"
        print(f"{name:14} {count('complete'):14g} {count('missing'):14g} {ratio:>20}")


if __name__ == "__main__":
    summarise()
