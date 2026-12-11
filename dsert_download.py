import argparse
import glob
import json
import os
import pickle
import re
from collections import defaultdict

REPO = "jeongyh98/DSERT-RoLL"
MODALITY_DIRS = {"thermal": "rectified_THERMAL_L", "event": "rectified_EVENT_L",
                 "rgb": "rectified_crop_RGB_L", "radar": "RADAR_Tilted"}
GB = 1024 ** 3


# metadata
def read_split_ids(root, name, found):
    ids, path = [], os.path.join(root, "split", f"{name}.txt")
    if not os.path.isfile(path):
        return ids
    with open(path) as f:
        for line in f:
            tok = re.split(r"[,\s]+", line.strip())[0].rstrip("/")
            if not tok:
                continue
            if "/" in tok:
                ids.append("/".join(tok.split("/")[-2:]))
            elif tok in found:
                ids.append(found[tok])
    return ids


def load_meta(root, ids_by_split):
    out = []
    for split, ids in ids_by_split.items():
        for sid in ids:
            p = os.path.join(root, sid, "label.pkl")
            if not os.path.isfile(p):
                continue
            with open(p, "rb") as f:
                lab = pickle.load(f)
            info = lab["info"]
            counts = [sum(1 for n in (fr.get("annos") or {}).get("name", [])
                          if str(n).lower() not in ("sign", "dontcare")) for fr in info]
            out.append(dict(id=sid, split=split, weather=sid.split("/")[0],
                            light=lab["meta"].get("light", "?"), frames=len(info),
                            density=sum(counts) / max(len(counts), 1)))
    return out


def fetch_sizes(repo, weathers):
    from huggingface_hub import HfApi
    api, sizes = HfApi(), defaultdict(int)
    for w in weathers:
        for item in api.list_repo_tree(repo, path_in_repo=w, repo_type="dataset", recursive=True):
            size = getattr(item, "size", None)            # folders have no size
            parts = item.path.split("/")
            if size is None or len(parts) < 3:
                continue
            sizes[("/".join(parts[:2]), parts[2])] += size
    return sizes


def seq_bytes(sizes, sid, mod_dirs):
    return sum(sizes.get((sid, d), 0) for d in list(mod_dirs) + ["label.pkl"])


# data selection
def diversify(seqs):
    groups = defaultdict(list)
    for m in seqs:
        groups[m["light"]].append(m)
    for g in groups.values():
        g.sort(key=lambda m: (-m["density"], m["id"]))
    firsts = [groups[k][0] for k in sorted(groups, key=lambda k: (-len(groups[k]), k))]
    seen = {m["id"] for m in firsts}
    rest = sorted((m for m in seqs if m["id"] not in seen), key=lambda m: (-m["density"], m["id"]))
    return firsts + rest


PROFILES = {                                   # multipliers applied to --fraction, per weather folder
    "balanced": {},
    "adverse": {"Clear": 0.4, "Fog": 1.2, "Heavy_Rain": 1.5, "Light_Rain": 1.5,
                "Light_Snow": 1.5, "Heavy_Snow": 1.5},
}


def plan_subset(meta, sizes, mod_dirs, fraction, min_per_weather, max_gb, min_per_cell=2, weights=None):
    weights = weights or {}
    picked, chosen = [], set()                           # picked: rank, weather, split, record

    def add(m, rank):
        if m["id"] not in chosen:
            chosen.add(m["id"])
            picked.append((rank, m["weather"], m["split"], m))

    cells = defaultdict(list)
    for m in meta:
        cells[(m["weather"], m["light"])].append(m)
    for _, seqs in sorted(cells.items()):
        ranked = sorted(seqs, key=lambda m: (-m["density"], m["id"]))
        val = [m for m in ranked if m["split"] == "val"]
        train = [m for m in ranked if m["split"] == "train"]
        first = val[:1] if min_per_cell >= 2 else []
        for m in (first + train + [m for m in val if m not in first])[:min_per_cell]:
            add(m, 0)

    buckets = defaultdict(list)
    for m in meta:
        buckets[(m["weather"], m["split"])].append(m)
    total_w = defaultdict(int)
    for (w, _), v in buckets.items():
        total_w[w] += len(v)
    for (w, sp), seqs in sorted(buckets.items()):
        n_w = min(total_w[w], max(min_per_weather, round(fraction * weights.get(w, 1.0) * total_w[w])))
        n_b = min(len(seqs), max(1, round(n_w * len(seqs) / total_w[w])))
        have = sum(1 for t in picked if (t[1], t[2]) == (w, sp))
        for rank, m in enumerate(diversify(seqs)):
            if have >= n_b:
                break
            if m["id"] not in chosen:
                add(m, 1 + rank)
                have += 1

    if sizes is not None and max_gb is not None:         # trim: highest rank number, or least important, first
        picked.sort(key=lambda t: (t[0], t[1], t[2]))
        while picked and sum(seq_bytes(sizes, t[3]["id"], mod_dirs) for t in picked) > max_gb * GB:
            picked.pop()
    return sorted((t[3] for t in picked), key=lambda m: (m["weather"], m["split"], m["id"]))


def print_coverage(meta, picks):
    lights = sorted({m["light"] for m in meta})
    weathers = sorted({m["weather"] for m in meta})
    have, got = defaultdict(int), defaultdict(int)
    for m in meta:
        have[(m["weather"], m["light"])] += 1
    for m in picks:
        got[(m["weather"], m["light"])] += 1
    print("\ncoverage, sequences picked/available per weather x lighting ('-' = none exist):")
    print(f"{'':<12}" + "".join(f"{lt:>13}" for lt in lights))
    missed = []
    for w in weathers:
        cells = []
        for lt in lights:
            if have[(w, lt)] == 0:
                cells.append("-")
            else:
                cells.append(f"{got[(w, lt)]}/{have[(w, lt)]}")
                if got[(w, lt)] == 0:
                    missed.append(f"{w}/{lt}")
        print(f"{w:<12}" + "".join(f"{c:>13}" for c in cells))
    if missed:
        print("not covered (trimmed by --max-gb or filtered out):", ", ".join(missed))


def print_plan(meta, picks, sizes, mod_dirs):
    avail, chosen = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0, 0.0])
    for m in meta:
        avail[m["weather"]][0] += 1
        avail[m["weather"]][1] += m["frames"]
    for m in picks:
        c = chosen[(m["weather"], m["split"])]
        c[0] += 1
        c[1] += m["frames"]
        c[2] += seq_bytes(sizes, m["id"], mod_dirs) / GB if sizes else 0.0
    print(f"\n{'weather':<12}{'split':<7}{'seqs':>5}{'frames':>9}{'GB':>8}   (of {'seqs':>4} available)")
    for (w, sp), (n, fr, gb) in sorted(chosen.items()):
        gbs = f"{gb:>8.1f}" if sizes else f"{'n/a':>8}"
        print(f"{w:<12}{sp:<7}{n:>5}{fr:>9}{gbs}   (of {avail[w][0]:>4})")
    tot_gb = f"{sum(seq_bytes(sizes, m['id'], mod_dirs) for m in picks) / GB:.1f} GB" if sizes else "size unknown"
    print(f"\nTOTAL {len(picks)} sequences, {sum(m['frames'] for m in picks)} frames, "
          f"{tot_gb} for {', '.join(mod_dirs)}")
    if sizes:
        full = sum(seq_bytes(sizes, m["id"], mod_dirs) for m in meta) / GB
        print(f"(the same sensor folders for ALL {len(meta)} sequences would be {full:.1f} GB)")
    print_coverage(meta, picks)


# download chosen data
def patterns_for(m, mod_dirs):
    return [f"{m['id']}/label.pkl"] + [f"{m['id']}/{d}/*" for d in mod_dirs]


def download(repo, out, picks, mod_dirs, chunk=6, workers=8):
    from huggingface_hub import snapshot_download
    for i in range(0, len(picks), chunk):                 # download in chunks
        grp = picks[i:i + chunk]
        pats = [p for m in grp for p in patterns_for(m, mod_dirs)]
        snapshot_download(repo, repo_type="dataset", local_dir=out, allow_patterns=pats, max_workers=workers)
        print(f"downloaded sequences {i + 1}-{i + len(grp)} of {len(picks)}")


def verify(out, picks, mod_dirs):
    bad = []
    for m in picks:
        for d in mod_dirs:
            n = len(glob.glob(os.path.join(out, m["id"], d, "*")))
            if n < m["frames"]:
                bad.append((m["id"], d, n, m["frames"]))
    return bad



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--out", default="DSERT-RoLL")
    ap.add_argument("--modalities", nargs="+", default=["thermal", "event"], choices=sorted(MODALITY_DIRS))
    ap.add_argument("--fraction", type=float, default=0.35, help="share of each weather condition to take")
    ap.add_argument("--min-per-weather", type=int, default=3)
    ap.add_argument("--max-gb", type=float, default=40.0, help="cap on the planned download (needs sizes)")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="balanced",
                    help="'adverse' takes fewer Clear and more Fog/Rain/Snow sequences")
    ap.add_argument("--weights", nargs="*", default=[], metavar="WEATHER=X",
                    help="per-weather multiplier on --fraction, e.g. Fog=0.5 Light_Snow=2 (overrides the profile)")
    ap.add_argument("--min-per-cell", type=int, default=2,
                    help="minimum sequences for EVERY weather x lighting combination that exists")
    ap.add_argument("--weather", nargs="*", default=None, help="only these weather folders, e.g. Clear Fog")
    ap.add_argument("--light", nargs="*", default=None, help="only these lighting labels, e.g. Normal Low_Light")
    ap.add_argument("--no-sizes", action="store_true", help="skip the Hub size lookup (disables --max-gb)")
    ap.add_argument("--skip-meta-download", action="store_true", help="metadata already on disk")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    ap.add_argument("--workers", type=int, default=8)
    args, _ = ap.parse_known_args()
    mod_dirs = [MODALITY_DIRS[m] for m in args.modalities]

    os.makedirs(args.out, exist_ok=True)
    if not args.skip_meta_download:
        from huggingface_hub import snapshot_download
        print("downloading split files and label.pkl for every sequence ...")
        snapshot_download(args.repo, repo_type="dataset", local_dir=args.out,
                          allow_patterns=["split/*", "*/label.pkl"], max_workers=args.workers)

    found = {p.split(os.sep)[-2]: "/".join(p.split(os.sep)[-3:-1])
             for p in glob.glob(os.path.join(args.out, "*", "*", "label.pkl"))}
    ids = {sp: read_split_ids(args.out, sp, found) for sp in ("train", "val")}
    meta = load_meta(args.out, ids)
    if args.weather:
        meta = [m for m in meta if m["weather"] in args.weather]
    if args.light:
        meta = [m for m in meta if m["light"] in args.light]
    if not meta:
        raise SystemExit("no sequences found: check --out, the split files, and --weather")
    print(f"metadata for {len(meta)} sequences "
          f"({sum(m['split'] == 'train' for m in meta)} train, {sum(m['split'] == 'val' for m in meta)} val)")

    sizes = None
    if not args.no_sizes:
        try:
            sizes = fetch_sizes(args.repo, sorted({m["weather"] for m in meta}))
        except Exception as e:                            # offline, rate limit, API change ...
            print(f"[warn] could not read file sizes from the Hub ({e!r}); continuing without a size cap")

    weights = dict(PROFILES[args.profile])
    weights.update({k: float(v) for k, v in (kv.split("=") for kv in args.weights)})
    picks = plan_subset(meta, sizes, mod_dirs, args.fraction, args.min_per_weather, args.max_gb,
                        args.min_per_cell, weights)
    print_plan(meta, picks, sizes, mod_dirs)
    with open(os.path.join(args.out, "subset_plan.json"), "w") as f:
        json.dump(picks, f, indent=1)
    print(f"plan saved to {os.path.join(args.out, 'subset_plan.json')}")
    if args.dry_run:
        return
    if not args.yes and input("\nProceed with the download? [y/N] ").strip().lower() != "y":
        raise SystemExit("cancelled")

    download(args.repo, args.out, picks, mod_dirs, workers=args.workers)
    bad = verify(args.out, picks, mod_dirs)
    if bad:
        print("\nINCOMPLETE (rerun the same command to resume):")
        for sid, d, n, want in bad:
            print(f"  {sid}/{d}: {n} of {want} files")
    else:
        print("\nall chosen sequences are complete")
    print(f"\nnext: python dsert_videomamba.py --root {args.out} --inspect")


if __name__ == "__main__":
    main()