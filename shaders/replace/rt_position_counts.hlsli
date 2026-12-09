// Position counters are consumed by the diagnostics build's positions_report.
// Leave their arguments unused in the normal shader so DXC can drop them too.
void rt_count(uint i, bool lanes)
{
#ifdef LARP_RT_POSITION_COUNTERS
    uint n = WaveActiveCountBits(lanes);
    if (WaveIsFirstLane() && n != 0u)
    {
        uint was;
        rt_counts.InterlockedAdd(RT_COUNTS_AT + 4u * i, n, was);
    }
#endif
}
