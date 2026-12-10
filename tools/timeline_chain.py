"""What sets the frame: the critical path of each frame in a LARP_TIMELINE file.

python tools/timeline_chain.py <file> [--frames N] [--show K]

From the start of each title Present, walks backwards: while the thread ran,
the time is that thread's (by its innermost zone, else "title code"); where it
had waited, the thread that set the event or released the semaphore it woke on
takes over at the moment it did. A wait nothing recorded woke stays on the
thread as "blocked on <handle>". Sums the path over the frames: by thread,
by thread and zone, and the hand-offs.
"""
import bisect, collections, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from timeline_read import read

WAKES = (20, 21, 22, 60)  # setevent, relsem, relmutex, layer set

def main():
    path = sys.argv[1]
    show = int(sys.argv[sys.argv.index('--show') + 1]) if '--show' in sys.argv else 3
    ev, zones, threads, per_s, ms = read(path)
    tick_ms = 1e3 / per_s
    by_thread = collections.defaultdict(list)
    for e in ev:
        by_thread[e[1]].append(e)
    # Waits per thread: (begin, end, handles, which handle woke it or None, kind).
    waits = collections.defaultdict(list)
    for tid, es in by_thread.items():
        open_wait = None
        for t, _, k, a, b in es:
            if k == 10:
                open_wait = [t, [a], 'wait']
            elif k == 12:
                open_wait = [t, [], 'waitmany']
            elif k == 13 and open_wait:
                open_wait[1].append(a)
            elif k == 30:
                open_wait = [t, [], 'sleep']
            elif k in (11, 14, 31) and open_wait:
                res = b
                woke = None
                if open_wait[2] == 'wait' and res == 0:
                    woke = open_wait[1]
                elif open_wait[2] == 'waitmany' and res < len(open_wait[1]):
                    # Any: the one at the index; all (result 0): every one, the latest signal decides.
                    woke = [open_wait[1][res]] if res > 0 else open_wait[1]
                waits[tid].append((open_wait[0], t, open_wait[1], woke, open_wait[2], res))
                open_wait = None
    wait_ends = {tid: [w[1] for w in ws] for tid, ws in waits.items()}
    signals = collections.defaultdict(list)  # handle -> [(t, tid, kind)]
    for t, tid, k, a, b in ev:
        if k in WAKES:
            signals[a].append((t, tid, k))
    sig_times = {h: [s[0] for s in v] for h, v in signals.items()}
    # Innermost zone at a time, per thread: list of (t, zone name or None) changes.
    zone_track = {}
    for tid, es in by_thread.items():
        stack, track = [], []
        for t, _, k, a, b in es:
            if k == 1:
                stack.append(zones.get(a, '?'))
                track.append((t, stack[-1]))
            elif k == 2 and stack:
                stack.pop()
                track.append((t, stack[-1] if stack else None))
            elif k in (72,):
                stack.append('layer: ExecuteCommandLists'); track.append((t, stack[-1]))
            elif k in (73,) and stack:
                stack.pop(); track.append((t, stack[-1] if stack else None))
            elif k == 70:
                stack.append('layer: Present'); track.append((t, stack[-1]))
            elif k == 71 and stack:
                stack.pop(); track.append((t, stack[-1] if stack else None))
        zone_track[tid] = track

    def zones_over(tid, t0, t1):
        """Ticks of [t0, t1] by innermost zone on tid."""
        track = zone_track.get(tid, [])
        times = [x[0] for x in track]
        i = bisect.bisect_right(times, t0) - 1
        cur = track[i][1] if i >= 0 else None
        out = collections.Counter()
        t = t0
        j = i + 1
        while j < len(track) and track[j][0] < t1:
            out[cur or 'title code'] += track[j][0] - t
            t, cur = track[j][0], track[j][1]
            j += 1
        out[cur or 'title code'] += t1 - t
        return out

    present = sorted(e[0] for e in ev if e[2] == 70)
    ptid = collections.Counter(e[1] for e in ev if e[2] == 70).most_common(1)[0][0]
    name = lambda tid: f'{tid} {threads.get(tid, "")[:40]}'
    by_thread_ms = collections.Counter()
    by_zone_ms = collections.Counter()
    handoffs = collections.Counter()
    blocked_unknown = collections.Counter()
    frames = 0
    total = 0
    examples = []
    for f in range(len(present) - 1):
        start, end = present[f], present[f + 1]
        tid, cur = ptid, end
        steps = []
        guard = 0
        while cur > start and guard < 10000:
            guard += 1
            ends = wait_ends.get(tid, [])
            i = bisect.bisect_right(ends, cur) - 1
            # Skip waits that ended at once (no block worth a hand-off) only if signalled before they began.
            if i < 0 or ends[i] <= start:
                seg = zones_over(tid, start, cur)
                for z, d in seg.items():
                    by_zone_ms[(name(tid), z)] += d
                by_thread_ms[name(tid)] += cur - start
                steps.append((tid, 'run', start, cur))
                break
            wb, we, handles, woke, wkind, res = waits[tid][i]
            if we < cur:
                seg = zones_over(tid, we, cur)
                for z, d in seg.items():
                    by_zone_ms[(name(tid), z)] += d
                by_thread_ms[name(tid)] += cur - we
                steps.append((tid, 'run', we, cur))
            # Who woke it: the latest signal on its handle(s) at or before the end, after the begin.
            best = None
            for h in (woke or []):
                st = sig_times.get(h)
                if not st:
                    continue
                k = bisect.bisect_right(st, we) - 1
                if k >= 0 and signals[h][k][0] >= wb:
                    if best is None or signals[h][k][0] > best[0]:
                        best = signals[h][k] + (h,)
            lo = max(wb, start)
            if best and best[1] != tid:
                ts, wtid, wk, h = best
                ts = max(ts, start)
                by_thread_ms['(wake latency)'] += we - ts if we > ts else 0
                handoffs[(name(tid), name(wtid), wkind)] += 1
                steps.append((tid, f'woken by {wtid}', ts, we))
                tid, cur = wtid, ts
            else:
                label = 'sleep' if wkind == 'sleep' else f'blocked ({wkind}, result {res})'
                blocked_unknown[(name(tid), label)] += we - lo
                by_thread_ms[name(tid) + ' [' + label + ']'] += we - lo
                steps.append((tid, label, lo, we))
                cur = wb
        frames += 1
        total += end - start
        if len(examples) < show:
            examples.append((start, end, steps))
    T = lambda x: x * tick_ms / max(frames, 1)
    print(f'{frames} frames, {T(total):.2f} ms a frame on average; present thread {name(ptid)}')
    print('\n== the critical path by thread (ms a frame)')
    for k, v in by_thread_ms.most_common(25):
        print(f'{T(v):7.2f}  {k}')
    print('\n== by thread and innermost zone (ms a frame)')
    for (th, z), v in by_zone_ms.most_common(30):
        print(f'{T(v):7.2f}  {th:48s} {z}')
    print('\n== hand-offs (waiter <- waker) per frame')
    for (a, b, k), v in handoffs.most_common(20):
        print(f'{v / frames:6.2f}  {a:48s} <- {b} ({k})')
    for start, end, steps in examples:
        print(f'\n== a frame: {ms(start):.1f} to {ms(end):.1f} ms, newest first')
        for tid, what, a, b in steps[:40]:
            print(f'   {ms(a):9.2f} - {ms(b):9.2f} ({(b - a) * tick_ms:6.2f} ms) {name(tid):48s} {what}')

main()
