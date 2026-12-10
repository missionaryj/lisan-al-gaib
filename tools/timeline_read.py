"""Reads a LARP_TIMELINE file (larp_tracy::timeline): events, zone names, thread names."""
import struct, collections

KINDS = {1: 'zone+', 2: 'zone-', 10: 'wait+', 11: 'wait-', 12: 'waitmany+', 13: 'waith', 14: 'waitmany-',
         20: 'setevent', 21: 'relsem', 22: 'relmutex', 23: 'resetevent', 30: 'sleep+', 31: 'sleep-',
         40: 'cv+', 41: 'cv-', 42: 'cvwake', 50: 'csslow', 51: 'srwslow', 60: 'layerset', 61: 'fenceask',
         62: 'fenceset', 70: 'present+', 71: 'present-', 72: 'exec+', 73: 'exec-', 74: 'qsignal', 75: 'qwait'}

def read(path):
    d = open(path, 'rb').read()
    assert d[:4] == b'LTL1'
    per_s, n = struct.unpack_from('<dQ', d, 4)
    off = 20
    raw = struct.iter_unpack('<QIIQQ', d[off:off + n * 32])
    ev = sorted(raw)  # by time
    off += n * 32
    (nz,) = struct.unpack_from('<I', d, off); off += 4
    zones = {}
    for _ in range(nz):
        ptr, ln = struct.unpack_from('<QI', d, off); off += 12
        zones[ptr] = d[off:off + ln].decode('utf-8', 'replace'); off += ln
    (nt,) = struct.unpack_from('<I', d, off); off += 4
    threads = {}
    for _ in range(nt):
        tid, ln = struct.unpack_from('<II', d, off); off += 8
        threads[tid] = d[off:off + ln].decode('utf-8', 'replace'); off += ln
    t0 = ev[0][0]
    ms = lambda t: (t - t0) * 1e3 / per_s
    return ev, zones, threads, per_s, ms
