# Samples a running larp.exe from outside: CPU per thread and the process's memory every
# $Every seconds, the GPU engines' use (gpu.csv) and its GPU memory, and a map of its committed
# memory by allocation every $MapEvery seconds. Writes into $Out: threads.csv, memory.csv, gpu.csv,
# memmap-<seconds>.csv. Ends when larp.exe ends.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File profile_sampler.ps1 -Out <folder>
param([string]$Out = '.', [string]$Name = 'larp', [switch]$Once, [int]$Every = 5, [int]$MapEvery = 60, [int]$WaitStart = 120)
$ErrorActionPreference = 'Stop'

Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

public static class LarpProbe {
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern IntPtr OpenThread(uint access, bool inherit, uint id);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern IntPtr OpenProcess(uint access, bool inherit, uint id);
    [DllImport("kernel32.dll")]
    static extern bool CloseHandle(IntPtr h);
    [DllImport("kernel32.dll")]
    static extern int GetThreadDescription(IntPtr h, out IntPtr desc);
    [DllImport("kernel32.dll")]
    static extern IntPtr LocalFree(IntPtr p);
    [DllImport("ntdll.dll")]
    static extern int NtQueryInformationThread(IntPtr h, int cls, out IntPtr info, int len, IntPtr ret);
    [DllImport("kernel32.dll")]
    static extern UIntPtr VirtualQueryEx(IntPtr p, IntPtr at, out MBI info, UIntPtr len);

    [StructLayout(LayoutKind.Sequential)]
    public struct MBI {
        public IntPtr BaseAddress, AllocationBase;
        public uint AllocationProtect; public ushort PartitionId;
        public UIntPtr RegionSize;
        public uint State, Protect, Type;
    }

    public static string Name(int tid) {
        IntPtr h = OpenThread(0x0800 /* QUERY_LIMITED */, false, (uint)tid);
        if (h == IntPtr.Zero) return "";
        try {
            IntPtr d;
            if (GetThreadDescription(h, out d) < 0 || d == IntPtr.Zero) return "";
            string s = Marshal.PtrToStringUni(d); LocalFree(d); return s ?? "";
        } finally { CloseHandle(h); }
    }

    public static ulong Start(int tid) {
        IntPtr h = OpenThread(0x0040 /* QUERY_INFORMATION */, false, (uint)tid);
        if (h == IntPtr.Zero) return 0;
        try {
            IntPtr a;
            return NtQueryInformationThread(h, 9 /* Win32StartAddress */, out a, IntPtr.Size, IntPtr.Zero) == 0 ? (ulong)a.ToInt64() : 0;
        } finally { CloseHandle(h); }
    }

    // Committed bytes by allocation base: base, type (private/mapped/image), committed, protect of the first committed region.
    public static List<ulong[]> Map(int pid) {
        var by = new Dictionary<ulong, ulong[]>();
        IntPtr p = OpenProcess(0x0400 /* QUERY_INFORMATION */, false, (uint)pid);
        if (p == IntPtr.Zero) return new List<ulong[]>();
        try {
            ulong at = 0; MBI m;
            while (VirtualQueryEx(p, new IntPtr((long)at), out m, (UIntPtr)Marshal.SizeOf(typeof(MBI))) != UIntPtr.Zero) {
                ulong size = (ulong)m.RegionSize;
                if (m.State == 0x1000 /* COMMIT */) {
                    ulong b = (ulong)m.AllocationBase.ToInt64();
                    ulong[] e;
                    if (!by.TryGetValue(b, out e)) { e = new ulong[] { b, m.Type, 0, m.Protect }; by[b] = e; }
                    e[2] += size;
                }
                ulong next = (ulong)m.BaseAddress.ToInt64() + size;
                if (next <= at) break;
                at = next;
            }
        } finally { CloseHandle(p); }
        return new List<ulong[]>(by.Values);
    }
}
'@

New-Item -ItemType Directory -Force $Out | Out-Null
$proc = $null
for ($i = 0; $i -lt $WaitStart -and -not $proc; $i++) {
    $proc = Get-Process $Name -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $proc) { Start-Sleep 1 }
}
if (-not $proc) { throw "$Name did not start" }
"sampling $Name pid $($proc.Id) into $Out"

$threads = Join-Path $Out 'threads.csv'
$memory = Join-Path $Out 'memory.csv'
$gpu = Join-Path $Out 'gpu.csv'
'seconds,tid,name,start,cpu_ms,base_priority' | Set-Content $threads -Encoding ascii
'seconds,private_gb,working_gb,threads,gpu_dedicated_gb,gpu_shared_gb' | Set-Content $memory -Encoding ascii
# Per adapter (luid) and engine type, the busiest engine's use over the last
# $Every seconds: by this process, and by every process (as Task Manager).
'seconds,luid,engtype,process_pct,all_pct' | Set-Content $gpu -Encoding ascii
$gpuEngines = $null
$gpuMemory = $null
try {
    $gpuEngines = New-Object System.Diagnostics.PerformanceCounterCategory 'GPU Engine'
    $gpuMemory = New-Object System.Diagnostics.PerformanceCounterCategory 'GPU Process Memory'
} catch { "no GPU counters: $_" }
$gpuBefore = @{}

# The GPU engines' use since the last call, as gpu.csv rows.
function Read-GpuUse([int]$procId, $t) {
    if (-not $gpuEngines) { return @() }
    $now = @{}
    $byEngine = @{}
    try { $samples = $gpuEngines.ReadCategory()['Utilization Percentage'] } catch { return @() }
    foreach ($inst in $samples.Values) {
        $name = $inst.InstanceName
        if ($name -notmatch '^pid_(\d+)_luid_(0x[0-9A-Fa-f]+_0x[0-9A-Fa-f]+)_phys_\d+_eng_(\d+)_engtype_(.*)$') { continue }
        $s = $inst.Sample
        $now[$name] = $s
        if (-not $gpuBefore.ContainsKey($name)) { continue }
        $pct = [System.Diagnostics.CounterSample]::Calculate($gpuBefore[$name], $s)
        if ($pct -le 0) { continue }
        $key = "$($Matches[2])|$($Matches[3])|$($Matches[4] -replace ',', ' ')"
        if (-not $byEngine.ContainsKey($key)) { $byEngine[$key] = @(0.0, 0.0) }
        $byEngine[$key][1] += $pct
        if ([int]$Matches[1] -eq $procId) { $byEngine[$key][0] += $pct }
    }
    $script:gpuBefore = $now
    # Engines of one type on one adapter: the busiest.
    $byType = @{}
    foreach ($key in $byEngine.Keys) {
        $luid, $eng, $type = $key -split '\|', 3
        $k = "$luid|$type"
        $v = $byEngine[$key]
        if (-not $byType.ContainsKey($k) -or $v[1] -gt $byType[$k][1]) { $byType[$k] = $v }
    }
    foreach ($k in $byType.Keys) {
        $v = $byType[$k]
        if ($v[1] -lt 0.5) { continue }
        $luid, $type = $k -split '\|', 2
        '{0},{1},{2},{3:0.0},{4:0.0}' -f $t, $luid, $type, [math]::Min(100, $v[0]), [math]::Min(100, $v[1])
    }
}

# This process's GPU memory, summed over adapters: dedicated, shared (GB).
function Read-GpuMemory([int]$procId) {
    $d = 0.0; $s = 0.0
    if ($gpuMemory) {
        try {
            $all = $gpuMemory.ReadCategory()
            foreach ($inst in $all['Dedicated Usage'].Values) { if ($inst.InstanceName -like "pid_$($procId)_*") { $d += $inst.RawValue } }
            foreach ($inst in $all['Shared Usage'].Values) { if ($inst.InstanceName -like "pid_$($procId)_*") { $s += $inst.RawValue } }
        } catch {}
    }
    @(($d / 1GB), ($s / 1GB))
}
[void](Read-GpuUse $proc.Id 0)
$started = Get-Date
$last = @{}
$names = @{}
$starts = @{}
$nextMap = 0
while (-not $proc.HasExited) {
    $proc.Refresh()
    $t = [math]::Round(((Get-Date) - $started).TotalSeconds, 1)
    $rows = New-Object System.Collections.Generic.List[string]
    foreach ($th in $proc.Threads) {
        try { $cpu = $th.TotalProcessorTime.TotalMilliseconds } catch { continue }
        $id = $th.Id
        if (-not $names.ContainsKey($id)) {
            $names[$id] = ([LarpProbe]::Name($id) -replace '[,"\r\n]', ' ')
            $starts[$id] = '0x{0:x}' -f [LarpProbe]::Start($id)
        }
        $before = if ($last.ContainsKey($id)) { $last[$id] } else { $cpu }
        $last[$id] = $cpu
        $d = [math]::Round($cpu - $before, 1)
        if ($d -gt 0) { $bp = try { $th.BasePriority } catch { '' }; $rows.Add("$t,$id,$($names[$id]),$($starts[$id]),$d,$bp") }
    }
    if ($rows.Count) { Add-Content $threads $rows -Encoding ascii }
    $gm = Read-GpuMemory $proc.Id
    Add-Content $memory ("{0},{1:0.000},{2:0.000},{3},{4:0.000},{5:0.000}" -f $t, ($proc.PrivateMemorySize64 / 1GB), ($proc.WorkingSet64 / 1GB), $proc.Threads.Count, $gm[0], $gm[1]) -Encoding ascii
    $gpuRows = @(Read-GpuUse $proc.Id $t)
    if ($gpuRows.Count) { Add-Content $gpu $gpuRows -Encoding ascii }
    if ($t -ge $nextMap) {
        $nextMap = $t + $MapEvery
        $map = [LarpProbe]::Map($proc.Id) | Sort-Object { $_[2] } -Descending
        $file = Join-Path $Out ("memmap-{0:0000}.csv" -f [int]$t)
        $lines = @('base,type,committed_mb,protect')
        foreach ($e in $map) {
            $type = switch ($e[1]) { 0x20000 { 'private' } 0x40000 { 'mapped' } 0x1000000 { 'image' } default { $e[1] } }
            $lines += ('0x{0:x},{1},{2:0.0},0x{3:x}' -f $e[0], $type, ($e[2] / 1MB), $e[3])
        }
        $lines | Set-Content $file -Encoding ascii
    }
    if ($Once -and $t -gt 0) { break }
    Start-Sleep $Every
}
"$Name ended after $([int]((Get-Date) - $started).TotalSeconds) s"
