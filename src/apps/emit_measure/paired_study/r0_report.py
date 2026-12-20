"""Derive R0 repeatability and timing from sealed, ordered acquisitions."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median, stdev

from .archive import encode, replay
from .evaluate import FRAMES, MONITORS, POSITIONS, ScanSpec, finite, score_scan, score_window
from .r0 import Plan


def _stats(values):
    a = [v for v in values if finite(v)]
    return dict(n=len(a), mean=fmean(a) if a else None, median=median(a) if a else None,
                sd=stdev(a) if len(a) > 1 else None, maximum=max(a) if a else None)


def _timing(windows, spec):
    differences = defaultdict(list)
    flags = Counter()
    matches = known = frames = tagged = hits = 0
    charges = {k: [] for k in MONITORS}
    deviation, quad_delta, scatter, elapsed = [], [], [], []
    for w in windows:
        score = score_window(w, spec)
        flags.update(score["flags"])
        hits += int(score["passed"] is True)
        for key, value in zip(MONITORS, score["charge_pc"]):
            charges[key].append(value)
        scatter.append(score["scatter_mm"])
        elapsed.append(w["elapsed_ns"] / 1e9)
        actual = w["readback"]
        if "current_readback_a" in actual:
            deviation.append(max(abs(a-b) for a, b in zip(actual["current_readback_a"], w["current_a"])))
        if "quad_current_a" in actual and "quad_readback_a" in actual:
            quad_delta.append(abs(actual["quad_current_a"]-actual["quad_readback_a"]))
        channels = [w["charge_windows"][k]["samples"] for k in MONITORS]
        for a, b, image in zip(*channels, w["frames"]):
            frames += 1
            tagged += int(image.get("frame_id") is not None)
            ids = [s.get("event_id") for s in (a, b, image)]
            if None not in ids:
                known += 1
                matches += int(len(set(ids)) == 1)
            for key, pair in (("ict1_ict2", (a, b)), ("ict1_image", (a, image)),
                              ("ict2_image", (b, image))):
                for stamp in ("source_timestamp", "received_at"):
                    x, y = (s.get(stamp) for s in pair)
                    differences[key + "_" + stamp].append(abs(x-y) if finite(x) and finite(y) else None)
    return dict(windows=len(windows), frames=frames, frame_ids=tagged,
                hits=hits, charge_pc={k: _stats(a) for k, a in charges.items()},
                frame_id_fraction=tagged/frames if frames else None,
                events_known=known, event_matches=matches,
                match_fraction=matches/known if known else None, flags=dict(flags),
                absolute_delta_s={key: _stats(values) for key, values in differences.items()},
                max_current_error_a=_stats(deviation), quad_current_error_a=_stats(quad_delta),
                frame_width_sd_mm=_stats(scatter), acquisition_s=_stats(elapsed))


def summarize(directory):
    events = replay(directory)
    config = events[0]["data"]["config"]
    plan = Plan(**dict(config["plan"], scan=ScanSpec(**config["plan"]["scan"])))
    targets = list(plan.schedule())
    outcome = events[-1]["data"]
    accepted, failures, scans = [], [], defaultdict(list)
    request = None
    attempt = 1
    for event in events:
        kind, data = event["kind"], event["data"]
        if kind == "request":
            slot = len(accepted)
            if (slot >= len(targets) or data["slot"] != slot or data["attempt"] != attempt
                    or any(data[key] != value for key, value in targets[slot].items())):
                raise ValueError("Request disagrees with R0 schedule")
            request = data
        elif kind == "failure":
            failures.append(dict(window_id=data["window_id"], error=data["error"], retry=data["retry"]))
            attempt += 1
        elif kind == "window":
            if any(data[key] != value for key, value in request.items()):
                raise ValueError("Window does not match its requested settings")
            accepted.append(data)
            attempt = 1
            if data["scan_id"]:
                scans[data["scan_id"]].append(data)
    if outcome["status"] == "completed" and (
            len(accepted) != len(targets) or outcome["restoration"] != "verified"):
        raise ValueError("Completed run is missing measurements or verified restore")

    completed, partial = [], {}
    for sid, rows in scans.items():
        if len(rows) < POSITIONS:
            partial[sid] = len(rows)
            continue
        result = score_scan(rows, plan.scan)
        fits = result["fits"]
        a, b = (fits[key]["emit_mm_mrad"] for key in ("per_frame", "mean_width"))
        result.update(setting=rows[0]["setting"], fit_delta_mm_mrad=a-b if None not in (a, b) else None)
        completed.append(result)
    grouped = {}
    for name in "OPQ":
        group = [s for s in completed if s["setting"] == name]
        values = [s["fits"]["per_frame"]["emit_mm_mrad"] for s in group]
        stats = _stats(values)
        stats.update(series_mm_mrad=values,
                     cv_percent=100*stats["sd"]/stats["mean"] if stats["sd"] is not None else None,
                     drift_percent=(100*(values[-1]/values[0]-1)
                                    if len(values) >= 2 and None not in (values[0], values[-1]) else None))
        grouped[name] = stats
    timing = [w for w in accepted if w["phase"] == "timing"]
    return dict(outcome=outcome, backend=config["contract"]["backend"],
                attempts=len(failures)+len(accepted), accepted=len(accepted), failures=failures,
                timing_windows=len(timing), by_timing_index={
                    str(i): _timing([w for w in timing if w["position"] == i], plan.scan)
                    for i in plan.timing_indices},
                all_windows=_timing(accepted, plan.scan), scans=completed, partial_scans=partial,
                by_setting=grouped)


def save_report(directory):
    """Derived files are siblings of the immutable journal, never inputs to scoring."""
    result = summarize(directory)
    root = Path(directory)
    with (root / "summary.json").open("xb") as f:
        f.write(encode(result) + b"\n")
    return result


def save_preview(directory, image_shape):
    """Save one contact sheet of the first, central and final settings of each scan."""
    import numpy as np
    from PIL import Image, ImageDraw

    root = Path(directory)
    points = [e["data"] for e in replay(root) if e["kind"] == "window"
              and e["data"]["scan_id"] and e["data"]["position"] in (0, POSITIONS//2, POSITIONS-1)]
    if not points:
        return
    scans = list(dict.fromkeys(w["scan_id"] for w in points))
    image = Image.new("L", (3*176, len(scans)*144), 245)
    draw = ImageDraw.Draw(image)
    for w in points:
        x = (w["position"] // 10)*176
        y = scans.index(w["scan_id"])*144
        draw.text((x+4, y+2), f"{w['scan_id']}   K1 {w['k1']:.5g}", fill=15)
        with np.load(root / w["artifacts"][FRAMES//2]["path"], allow_pickle=False) as raw:
            data = np.asarray(raw["raw"], dtype=float).reshape(image_shape)
        lo, hi = np.nanpercentile(data, (1., 99.9))
        panel = Image.fromarray(np.clip(255*(data-lo)/max(1e-12, hi-lo), 0, 255).astype("uint8"))
        panel.thumbnail((168, 120))
        image.paste(panel, (x+(176-panel.width)//2, y+17+(120-panel.height)//2))
    with (root / "preview.png").open("xb") as out:
        image.save(out, format="PNG")
