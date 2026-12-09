//! `LARP_LOOP_EXIT`'s stuck flag (`lower.rs` `stuck_flag`, an internal i32 global in DXIL
//! address space 0, HLSL's `static`) is each invocation's own: a synthetic console compute
//! program in which only some lanes meet the iteration limit is translated, validated and run
//! on the host GPU and on WARP, and every lane reports what its loops did.
//!
//! The program (wave32, 64 threads a group, several groups):
//!
//! - loop A: lanes with `(tid & 3) | group == 0` (every fourth lane of group 0) never leave
//!   by their own test, so they meet the compute limit (4,096) and set the flag; every other
//!   lane leaves after one iteration;
//! - loop B: every lane would run 8 iterations; a lane whose flag is set leaves at the first
//!   latch, after 1.
//!
//! Each lane stores `A << 16 | B`. Were the flag shared by the lanes of a wave, a group or
//! the dispatch, lanes that never met the limit would read it set and leave loop B after 1.

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::buffer_tests::gpu::{ONE_AT_A_TIME, buffer, device, transition};
use super::host::Host;
use super::{HostShader, lower, validator};
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{io, ir, resource, structure};

const THREADS: u32 = 64;
const GROUPS: u32 = 4;
const EXEC_LO: u32 = 126;
const VCC_LO: u32 = 106;

const fn s_mov_b32(sdst: u32, src0: u32) -> u32 {
    0xBE80_0300 | sdst << 16 | src0
}
const fn s_and_b32(sdst: u32, src0: u32, src1: u32) -> u32 {
    0x8000_0000 | 0x0E << 23 | sdst << 16 | src1 << 8 | src0
}
/// SOPP with a branch offset in dwords from the next instruction.
const fn sopp(op: u32, offset: i16) -> u32 {
    0xBF80_0000 | op << 16 | offset as u16 as u32
}
const fn vop1_mov(vdst: u32, src0: u32) -> u32 {
    0x7E00_0200 | vdst << 17 | src0
}
const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | (vsrc1 & 0xFF) << 9 | src0
}
const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | op << 17 | (vsrc1 & 0xFF) << 9 | src0
}
const V: u32 = 256;
const fn inline(n: u32) -> u32 {
    128 + n
}
const V_LSHLREV_B32: u32 = 0x1A;
const V_AND_B32: u32 = 0x1B;
const V_OR_B32: u32 = 0x1C;
const V_ADD_NC_U32: u32 = 0x25;
const V_CMP_EQ_U32: u32 = 0xC2;
const V_CMP_GT_U32: u32 = 0xC4;
const S_BRANCH: u32 = 0x02;
const S_CBRANCH_EXECZ: u32 = 0x08;

/// The console program (see the module notes). User SGPRs: s0..s3 root constants, s4 the
/// table of the output buffer; s5 the group id.
fn program() -> Vec<u32> {
    program_with(&[
        // A: header
        vop2(V_ADD_NC_U32, 1, inline(1), V + 1),
        vopc(V_CMP_EQ_U32, inline(0), V + 2),       // stay while v2 == 0
        s_and_b32(EXEC_LO, EXEC_LO, VCC_LO),
        sopp(S_CBRANCH_EXECZ, 1),                   // -> A exit
        sopp(S_BRANCH, -5),                         // A latch -> A header
        // A exit
        s_mov_b32(EXEC_LO, 20),
        // B: header
        vop2(V_ADD_NC_U32, 3, inline(1), V + 3),
        vopc(V_CMP_GT_U32, inline(8), V + 3),       // stay while 8 > v3
        s_and_b32(EXEC_LO, EXEC_LO, VCC_LO),
        sopp(S_CBRANCH_EXECZ, 1),                   // -> B exit
        sopp(S_BRANCH, -5),                         // B latch -> B header
        // B exit
        s_mov_b32(EXEC_LO, 20),
    ])
}

/// Loops nested: an outer loop of 4 passes (count in v1) around an inner loop (count of all
/// its iterations in v3) that the lanes with `(tid & 3) | group == 0` never leave by their own
/// test, and every other lane leaves after one iteration. Each lane stores `outer << 16 |
/// inner`. A lane cut by the inner loop's limit must leave the outer loop at its next latch
/// (outer 1, inner 4,096); were the inner loop entered again on each outer pass with a fresh
/// count, it would run to the limit four times (outer 4, inner 16,384).
fn nested_program() -> Vec<u32> {
    program_with(&[
        // outer: header
        vop2(V_ADD_NC_U32, 1, inline(1), V + 1),
        s_mov_b32(22, EXEC_LO),                     // s22 = exec at the outer pass
        // inner: header
        vop2(V_ADD_NC_U32, 3, inline(1), V + 3),
        vopc(V_CMP_EQ_U32, inline(0), V + 2),       // stay while v2 == 0
        s_and_b32(EXEC_LO, EXEC_LO, VCC_LO),
        sopp(S_CBRANCH_EXECZ, 1),                   // -> inner exit
        sopp(S_BRANCH, -5),                         // inner latch -> inner header
        // inner exit
        s_mov_b32(EXEC_LO, 22),
        vopc(V_CMP_GT_U32, inline(4), V + 1),       // stay while 4 > v1
        s_and_b32(EXEC_LO, EXEC_LO, VCC_LO),
        sopp(S_CBRANCH_EXECZ, 1),                   // -> outer exit
        sopp(S_BRANCH, -12),                        // outer latch -> outer header
        // outer exit
        s_mov_b32(EXEC_LO, 20),
    ])
}

/// The program around `loops`: counts in v1 and v3 start at 0, v2 = `(tid & 3) | group`,
/// s20 = exec; after them each lane stores `v1 << 16 | v3` at its index.
fn program_with(loops: &[u32]) -> Vec<u32> {
    let mut w = vec![
        s_mov_b32(21, 5), // s21 = group id
        s_mov_b32(5, inline(0)),
    ];
    // s_load_dwordx4 s[8:11], s[4:5], 0
    w.extend([0x3D << 26 | 0x02 << 18 | 8 << 6 | 4 >> 1, 125 << 25]);
    w.extend([
        vop1_mov(1, inline(0)),                     // v1 = loop A count
        vop1_mov(3, inline(0)),                     // v3 = loop B count
        vop2(V_AND_B32, 2, inline(3), V),           // v2 = tid & 3
        vop2(V_OR_B32, 2, 21, V + 2),               // v2 |= group
        s_mov_b32(20, EXEC_LO),                     // s20 = exec
    ]);
    w.extend_from_slice(loops);
    w.extend([
        vop2(V_LSHLREV_B32, 4, inline(16), V + 1), // v4 = A << 16
        vop2(V_OR_B32, 4, V + 4, V + 3),           // v4 |= B
        vop1_mov(5, 21),                           // v5 = group
        vop2(V_LSHLREV_B32, 5, inline(6), V + 5),  // v5 = group * 64
        vop2(V_ADD_NC_U32, 5, V + 5, V),           // v5 += tid
        vop2(V_LSHLREV_B32, 5, inline(2), V + 5),  // v5 *= 4
    ]);
    // buffer_store_dword v4, v5, s[8:11], 0 offen
    w.extend([0xE000_0000 | 0x1C << 18 | 1 << 12, 0x80 << 24 | (8 >> 2) << 16 | 4 << 8 | 5]);
    w.push(sopp(0x01, 0)); // s_endpgm
    w
}

fn translate() -> HostShader {
    translate_words(&program())
}

fn translate_words(words: &[u32]) -> HostShader {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1 | 1 << 7, // 5 user SGPRs (s0..s4), the group id in s5
            threads: [THREADS, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let l = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower");
    HostShader {
        stage: HwStage::Cs,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: Vec::new(),
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        half_views: l.half_views,
        half_accesses: l.half_accesses,
        lds_meetings: l.lds_meetings,
        constant_reads: l.constant_reads,
        slot_views: l.slot_views,
    }
}

/// Runs `GROUPS` groups of `shader`; the dword each invocation stored.
fn dispatch(host: &Host, shader: &HostShader) -> Result<Vec<u32>, String> {
    let (root, pso) = host.compute_pipeline(shader)?;
    let device = &host.device;
    let words = (THREADS * GROUPS) as u64;
    let e = |e: windows::core::Error| e.to_string();
    // SAFETY: D3D12 calls on live objects with valid descriptions; the list's resources
    // outlive its execution (waited for below).
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .map_err(e)?;
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(e)?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(e)?;
        let target = buffer(device, 4 * words, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        let back = buffer(device, 4 * words, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .map_err(e)?;
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: words as u32,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        device.CreateUnorderedAccessView(&target, None, Some(&uav), heap.GetCPUDescriptorHandleForHeapStart());
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pso);
        // Root views after the user data, by slot then kind (`Host::root_signature_for`);
        // every one reads zeros, so the table's list (t252) names heap slot 0.
        let mut views: Vec<(u8, u8)> = shader
            .root_cbvs
            .iter()
            .map(|&r| (r, 0))
            .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
            .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
            .collect();
        views.sort_unstable();
        views.dedup();
        let zero_va = zeros.GetGPUVirtualAddress();
        let mut scratch = Vec::new();
        for (k, &(_, kind)) in views.iter().enumerate() {
            let param = 1 + k as u32;
            match kind {
                0 => list.SetComputeRootConstantBufferView(param, zero_va),
                1 => list.SetComputeRootShaderResourceView(param, zero_va),
                _ => {
                    let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                    scratch.push(b);
                }
            }
        }
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
        list.Dispatch(GROUPS, 1, 1);
        list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.CopyBufferRegion(&back, 0, &target, 0, 4 * words);
        list.Close().map_err(e)?;
        queue.ExecuteCommandLists(&[Some(list.cast().map_err(e)?)]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(e)?;
        queue.Signal(&fence, 1).map_err(e)?;
        let start = std::time::Instant::now();
        while fence.GetCompletedValue() < 1 {
            if let Err(err) = device.GetDeviceRemovedReason() {
                return Err(format!("device removed: {err}"));
            }
            if start.elapsed().as_secs() > 60 {
                return Err("the dispatch did not complete".to_owned());
            }
            std::thread::yield_now();
        }
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).map_err(e)?;
        let out = std::slice::from_raw_parts(p.cast::<u32>(), words as usize).to_vec();
        back.Unmap(0, None);
        Ok(out)
    }
}

/// `cargo test -p larp-shader --lib loop_exit_flag -- --ignored --nocapture`; with
/// `LARP_LOOP_EXIT_DXIL=<file>` the translated container is also written there (for
/// `dxc -dumpbin`).
#[test]
#[ignore = "runs on the host GPU and WARP"]
fn loop_exit_flag_is_each_invocations_own() {
    assert!(super::loop_exit(), "LARP_LOOP_EXIT is off");
    assert_eq!(super::loop_limit(), lower::LOOP_LIMIT, "a compute loop's limit is then 4,096");
    let shader = translate();
    if let Ok(path) = std::env::var("LARP_LOOP_EXIT_DXIL") {
        std::fs::write(path, &shader.dxil).expect("write the container");
    }
    let mut copy = shader.dxil.clone();
    validator::Validator::load(validator::Validator::default_path().as_deref())
        .expect("dxil.dll")
        .validate(&mut copy)
        .expect("DXIL validation failed");
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let host = match device(warp) {
            Ok(host) => host,
            Err(e) => {
                eprintln!("no SM 6.6 {label} device ({e}); skipped");
                continue;
            }
        };
        let got = dispatch(&host, &shader).unwrap_or_else(|e| panic!("{label}: {e}"));
        let (mut stuck, mut free) = (0, 0);
        for (i, &w) in got.iter().enumerate() {
            let (tid, group) = (i as u32 % THREADS, i as u32 / THREADS);
            let (a, b) = (w >> 16, w & 0xFFFF);
            if tid & 3 == 0 && group == 0 {
                // stopped by the limit in loop A, so loop B leaves at its first latch
                assert!(a >= 4095 && b == 1, "{label}: group {group} lane {tid}: A {a} B {b}");
                stuck += 1;
            } else {
                assert!(a == 1 && b == 8, "{label}: group {group} lane {tid}: A {a} B {b}, want A 1 B 8");
                free += 1;
            }
        }
        // SAFETY: plain DXGI calls with valid out pointers.
        let adapter = unsafe {
            windows::Win32::Graphics::Dxgi::CreateDXGIFactory2::<windows::Win32::Graphics::Dxgi::IDXGIFactory4>(
                windows::Win32::Graphics::Dxgi::DXGI_CREATE_FACTORY_FLAGS(0),
            )
            .and_then(|f| f.EnumAdapterByLuid::<windows::Win32::Graphics::Dxgi::IDXGIAdapter1>(host.device.GetAdapterLuid()))
            .and_then(|a| a.GetDesc1())
            .map(|d| String::from_utf16_lossy(&d.Description).trim_end_matches('\0').to_owned())
            .unwrap_or_default()
        };
        eprintln!(
            "{label} ({adapter}): {stuck} lanes met the limit (A {}, B 1), {free} did not (A 1, B 8); first words {:08x?}",
            got[0] >> 16,
            &got[..8]
        );
        ran += 1;
    }
    assert!(ran > 0, "no SM 6.6 device");
}

/// Nested loops ([`nested_program`]): a lane cut by the inner loop's limit leaves the outer
/// loop at its next latch, so its work stays at one limit (the limits do not multiply, as in
/// larpcity/larp issue 2974); every other lane runs the outer loop's 4 passes.
/// `cargo test -p larp-shader --lib nested_loop_cut -- --ignored --nocapture`.
#[test]
#[ignore = "runs on the host GPU and WARP"]
fn nested_loop_cut_leaves_the_outer_loop() {
    assert!(super::loop_exit(), "LARP_LOOP_EXIT is off");
    assert_eq!(super::loop_limit(), lower::LOOP_LIMIT, "a compute loop's limit is then 4,096");
    let shader = translate_words(&nested_program());
    let mut copy = shader.dxil.clone();
    validator::Validator::load(validator::Validator::default_path().as_deref())
        .expect("dxil.dll")
        .validate(&mut copy)
        .expect("DXIL validation failed");
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let host = match device(warp) {
            Ok(host) => host,
            Err(e) => {
                eprintln!("no SM 6.6 {label} device ({e}); skipped");
                continue;
            }
        };
        let got = dispatch(&host, &shader).unwrap_or_else(|e| panic!("{label}: {e}"));
        let (mut stuck, mut free) = (0, 0);
        for (i, &w) in got.iter().enumerate() {
            let (tid, group) = (i as u32 % THREADS, i as u32 / THREADS);
            let (outer, inner) = (w >> 16, w & 0xFFFF);
            if tid & 3 == 0 && group == 0 {
                assert!(
                    outer == 1 && (4095..=4096).contains(&inner),
                    "{label}: group {group} lane {tid}: outer {outer} inner {inner}, want outer 1 inner ~4096"
                );
                stuck += 1;
            } else {
                assert!(outer == 4 && inner == 4, "{label}: group {group} lane {tid}: outer {outer} inner {inner}, want 4 and 4");
                free += 1;
            }
        }
        eprintln!("{label}: {stuck} lanes cut in the inner loop (outer 1, inner {}), {free} ran 4 and 4", got[0] & 0xFFFF);
        ran += 1;
    }
    assert!(ran > 0, "no SM 6.6 device");
}
