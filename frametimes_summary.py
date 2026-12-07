"""Summarize a RUST_FRAME_TIMES CSV (seconds,ms) from a larp run.

usage: python frametimes_summary.py frame-times.csv [--skip SECONDS]

--skip drops the first SECONDS (loading, shader compiles) so the numbers
describe gameplay.
"""
import argparse
import csv
import statistics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--skip", type=float, default=0.0)
    a = ap.parse_args()

    rows = []
    with open(a.csv, newline="") as f:
        for r in csv.DictReader(f):
            t, ms = float(r["seconds"]), float(r["ms"])
            if t >= a.skip:
                rows.append((t, ms))
    if len(rows) < 2:
        print("not enough frames")
        return

    ms = [m for _, m in rows]
    span = rows[-1][0] - rows[0][0] + rows[0][1] / 1000
    s = sorted(ms)

    def pct(p):
        return s[min(len(s) - 1, int(round((len(s) - 1) * p)))]

    # "1% low": the average FPS over the slowest 1% of frames.
    def low(share):
        n = max(1, int(len(s) * share))
        return 1000 / statistics.fmean(s[-n:])

    median = statistics.median(ms)
    print(f"frames {len(ms)} over {span:.1f} s")
    print(f"average {len(ms) / span:.1f} fps ({statistics.fmean(ms):.2f} ms)")
    print(f"median frame {median:.2f} ms, 95th {pct(0.95):.2f}, 99th {pct(0.99):.2f}, worst {s[-1]:.1f} ms")
    print(f"1% low {low(0.01):.1f} fps, 0.1% low {low(0.001):.1f} fps")
    for limit in (33.4, 50.0, 100.0):
        n = sum(1 for m in ms if m > limit)
        print(f"frames over {limit:.0f} ms: {n} ({n / span * 60:.1f} per minute)")
    spikes = sum(1 for m in ms if m > 2 * median)
    print(f"stutters (over 2x the median): {spikes} ({spikes / span * 60:.1f} per minute)")
    steps = sorted(abs(x - y) for x, y in zip(ms, ms[1:]))
    print(f"frame-to-frame change: median {steps[len(steps) // 2]:.2f} ms, 95th {steps[int(len(steps) * 0.95)]:.2f} ms")


if __name__ == "__main__":
    main()
