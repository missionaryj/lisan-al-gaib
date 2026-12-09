//! Typed buffer accesses as the console's buffer unit makes them, after
//! cool_fox 9a6c829d6 (whose `valu_tests` these follow):
//!
//! - Normalized buffer codes load as the float nearest their quotient
//!   (`lower.rs` `norm_quotient`; VIctory da82e444). The
//!   method itself is checked for every code of every width it takes, on
//!   the CPU, against an independent integer division oracle (including
//!   both orders of contraction).
//! - d16 data through a typed view of an integer format the program picks
//!   from the view heap keeps its 16 bits (`lower.rs` `integer_view`,
//!   `shader.rs` `VIEW_INTEGER`; VIctory 4243a96a).
//!
//! On Windows, synthetic console programs are translated and run on the
//! host GPU and on WARP, their results compared bit for bit.

/// Round the exact rational to a binary32 significand with integer division.
fn nearest(a: u32, d: u32) -> u32 {
    if a == 0 { return 0; }
    let mut shift = d.ilog2() - a.ilog2();
    if a << shift < d { shift += 1; }
    let scaled = u64::from(a) << (23 + shift);
    let den = u64::from(d);
    let significand = scaled / den;
    let twice_remainder = (scaled % den) * 2;
    let up = twice_remainder > den || (twice_remainder == den && significand & 1 != 0);
    ((127 - shift) << 23) + (significand as u32 + u32::from(up) - (1 << 23))
}

/// The high product is an exact binary scaling. Check every possible code,
/// including both endpoints and widths 11 and 12, against an integer oracle.
#[test]
fn normalized_quotients_are_nearest_for_every_code() {
    for w in 1..=16 {
        let n = 1u32 << w;
        let (hi, lo) = super::lower::norm_scales(w);
        for a in 0..n {
            let x = a as f32;
            let want = nearest(a, n - 1);
            let separated = x * hi + x * lo;
            assert_eq!(separated.to_bits(), want, "{w}-bit code {a}");
            assert_eq!(x.mul_add(lo, x * hi).to_bits(), want);
            assert_eq!(x.mul_add(hi, x * lo).to_bits(), want);
        }
    }
}

#[cfg(windows)]
pub(super) mod gpu {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;

    use super::super::host::Host;
    use super::super::{HostShader, lower, validator};
    use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// SOP1 `s_mov_b32 sdst, src0`.
    const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0` (soffset = null).
    const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25]
    }

    /// VOP1 `op vdst, src0` (`src0`: 0..105 = SGPR, 256..511 = VGPR).
    const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    }

    /// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off`.
    const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    /// MTBUF `op vdata, off, s[srsrc:srsrc+3], 0 format:format` (at byte 0).
    const fn mtbuf(op: u8, vdata: u8, srsrc: u8, format: u8) -> [u32; 2] {
        [
            0x3A << 26 | (format as u32 & 0x7F) << 19 | (op as u32 & 7) << 16,
            0x80 << 24 | (op as u32 >> 3 & 1) << 21 | (srsrc as u32 >> 2 & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    const fn sgpr(n: u8) -> u16 {
        n as u16
    }

    const fn vgpr(n: u8) -> u16 {
        256 + n as u16
    }

    /// MUBUF `op vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen] offset:byte_off`
    /// (soffset the inline constant 0).
    const fn mubuf(op: u8, vdata: u8, vaddr: u8, srsrc: u8, idxen: bool, byte_off: u16) -> [u32; 2] {
        [
            0x38 << 26 | (op as u32 >> 7 & 1) << 25 | (op as u32 & 0x7F) << 18 | (idxen as u32) << 13 | (byte_off as u32 & 0xFFF),
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    }

    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], s<soffset>`.
    const fn s_load_dwordx4_at(dst: u8, base: u8, soffset: u8) -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), (soffset as u32) << 25]
    }

    /// A one-thread console compute program: 4 dwords of root constants in
    /// `s0..s3` (copied to `v1..v4`), the descriptor of a raw buffer from a
    /// table (user data `s4`) in `s[8:11]`; runs `body`, then stores `v0` to
    /// byte 0 of the buffer. Translated, and validated where `dxil.dll` is.
    fn build_valu_cs(body: &[u32]) -> HostShader {
        build_cs(body, false)
    }

    /// [`build_valu_cs`], with `heap` the view heap's address in `s6` (a
    /// `ResourceHeap` parameter; the body sets `s7`), for descriptors the
    /// body picks from it.
    fn build_cs(body: &[u32], heap: bool) -> HostShader {
        build_cs_full(body, heap, [1, 1, 1], false, false, None, |_| {})
    }

    /// [`build_cs`] for `threads`, a wave64 program with `wave64`; `emitted`: through
    /// [`super::super::emit`] (its retries included, such as taking per-lane branches
    /// wave-wide), else lowered once.
    fn build_cs_with(body: &[u32], heap: bool, threads: [u32; 3], wave64: bool, emitted: bool) -> HostShader {
        build_cs_full(body, heap, threads, wave64, emitted, None, |_| {})
    }

    fn build_cs_with_table_entry(
        body: &[u32],
        heap: bool,
        extra_uav: Option<u32>,
        check: impl FnOnce(&lower::Lowered),
    ) -> HostShader {
        build_cs_full(body, heap, [1, 1, 1], false, false, extra_uav, check)
    }

    fn build_cs_full(
        body: &[u32],
        heap: bool,
        threads: [u32; 3],
        wave64: bool,
        emitted: bool,
        extra_uav: Option<u32>,
        check: impl FnOnce(&lower::Lowered),
    ) -> HostShader {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        for i in 0..4u8 {
            words.push(vop1(0x001, i + 1, sgpr(i)));
        }
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        words.push(S_ENDPGM);
        let mut native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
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
                rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
                threads,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        if let Some(table_offset_dwords) = extra_uav {
            native.used.push(UsedResource { table_offset_dwords, ..native.used[0] });
        }
        if heap {
            native.layout.push(RootParam {
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 6,
                slot: 2,
            });
            native.io = StageIo::Cs(ComputeIo {
                rsrc2: 8 << 1, // 8 user SGPRs: s0..s7
                threads,
            });
        }
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        if emitted {
            let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
            // Run the public path as a reference, then exercise the path
            // that reuses the ordinary analysis. Keep the handle and branch
            // observations of just the latter for the checks below.
            let prior_handles = super::super::shader::HEAP_HANDLES.take();
            let prior_widened = super::super::WIDENED.get();
            let reference = super::super::emit(&c, &native, &p, &st, &io, &res).expect("reference emit");
            super::super::shader::HEAP_HANDLES.set(prior_handles);
            super::super::WIDENED.set(prior_widened);
            let shader = super::super::emit_analyzed(&c, &native, &p, &st, &io, &res, true).expect("emit");
            assert_eq!(shader, reference);
            if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy).expect("DXIL validation failed");
            }
            return shader;
        }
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
        check(&l);
        let shader = HostShader {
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
        };
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    /// Stores `v1` to the buffer, then reads it back into `v0` with the
    /// tbuffer load `op` in buffer format `format`.
    fn tbuffer_load_of_v1(op: u8, format: u8) -> HostShader {
        let mut body = buffer_store_dword(1, 8, 0).to_vec();
        body.extend(mtbuf(op, 0, 8, format));
        build_valu_cs(&body)
    }

    #[test]
    fn scalar_uint_table_uav_emits_integer_load_and_full_mask_store() {
        use super::super::by_hash::{Lowering, enter_lowering};

        let _lowering = enter_lowering(Lowering {
            uint_buffer: Some((4, 480)),
            ..Lowering::default()
        });
        for (dword, format, ty) in [(480, 0x105, "i32"), (484, 0x409, "f32")] {
            let mut body = vec![vop1(0x001, 5, 128)]; // element 0
            let mut descriptor = s_load_dwordx4(12, 4);
            descriptor[1] |= dword * 4;
            body.extend(descriptor);
            body.extend(mubuf(0x07, 1, 5, 12, true, 0));
            body.extend(mubuf(0x00, 0, 5, 12, true, 0));
            // Put the next descriptor inside the same declared UAV range; it is not the UINT view.
            build_cs_with_table_entry(&body, false, Some(480), |lowered| {
                assert_eq!(
                    lowered.typed_buffer_accesses,
                    [
                        (format!("dx.op.bufferStore.{ty}"), [0x100a, format], Some(15)),
                        (format!("dx.op.bufferLoad.{ty}"), [0x100a, format], None),
                    ],
                    "table dword {dword}"
                );
            });
        }
    }

    /// One GPU test at a time (several at once on WARP have hung or
    /// crashed the test process in cool_fox's runs).
    pub(in crate::emit) static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

    pub(in crate::emit) fn device(warp: bool) -> Result<Host, String> {
        let err = |e: windows::core::Error| e.message().to_string();
        // SAFETY: plain D3D12/DXGI calls with valid out pointers.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
            let mut device: Option<ID3D12Device> = None;
            if warp {
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().map_err(err)?;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
            } else {
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
                if let Some(made) = &device
                    && let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter1>(made.GetAdapterLuid())
                    && let Ok(desc) = adapter.GetDesc1()
                    && (desc.Flags & 2 != 0 || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c))
                {
                    return Err("the default device is the software adapter".to_owned());
                }
            }
            let device = device.ok_or("no device")?;
            let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
            device
                .CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut sm).cast(), size_of_val(&sm) as u32)
                .map_err(err)?;
            if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                return Err(format!("SM {:#x} only", sm.HighestShaderModel.0));
            }
            Ok(Host { device })
        }
    }

    pub(in crate::emit) fn buffer(device: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if heap == D3D12_HEAP_TYPE_DEFAULT {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: valid descriptions and out pointer.
        unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }
            .expect("CreateCommittedResource");
        r.expect("a buffer")
    }

    pub(in crate::emit) fn transition(r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: a borrowed pointer the barrier never releases.
                    pResource: unsafe { std::mem::transmute_copy(r) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: from,
                    StateAfter: to,
                }),
            },
        }
    }

    /// What the view heap holds besides the raw view of the buffer at slot
    /// 0: at `slot`, a typed view of `format` of 4 elements, and the host's
    /// table of strides by slot ([`super::super::SLOT_STRIDES`]) its
    /// `stride` there. An unordered view of the buffer from byte 64 (for
    /// stores; the translation reads a view the program picks from the heap
    /// and does not write as a shader resource), or with `read` a shader
    /// resource view of other memory whose first two dwords are those.
    #[derive(Clone, Copy)]
    struct Typed {
        slot: u32,
        format: DXGI_FORMAT,
        stride: u32,
        read: Option<[u32; 2]>,
    }

    /// Runs `shader` once per case (the case in its root constants) on
    /// `host`; the dword it stores, per case. The table's list (t252), the
    /// shifts (t253) and every other root view the translation declares
    /// read zeros (the table's descriptor is the raw view at heap slot 0),
    /// but the table of strides, which holds `typed`'s.
    fn run(host: &Host, shader: &HostShader, cases: &[[u32; 4]], typed: Option<Typed>) -> Result<Vec<u32>, String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        let n = cases.len() as u64;
        // SAFETY: D3D12 calls on live objects with valid descriptions; the
        // list's resources outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .map_err(|e| e.to_string())?;
            let target = buffer(device, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, 4 * n.max(1), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: 64,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateUnorderedAccessView(&target, None, Some(&uav), cpu);
            for k in 1..16 {
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k * step };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), at);
            }
            let strides = buffer(device, 1 << 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            strides.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 1 << 16);
            let mut _source = None;
            if let Some(t) = typed {
                p.cast::<u32>().add(t.slot as usize).write(t.stride);
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + t.slot as usize * step };
                match t.read {
                    None => {
                        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: t.format,
                            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_UAV { FirstElement: 8, NumElements: 4, ..Default::default() },
                            },
                        };
                        device.CreateUnorderedAccessView(&target, None, Some(&view), at);
                    }
                    Some(words) => {
                        let b = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                        let mut q = std::ptr::null_mut();
                        b.Map(0, None, Some(&mut q)).map_err(|e| e.to_string())?;
                        std::ptr::write_bytes(q.cast::<u8>(), 0, 256);
                        std::ptr::copy_nonoverlapping(words.as_ptr(), q.cast::<u32>(), 2);
                        b.Unmap(0, None);
                        let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: t.format,
                            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: 4, ..Default::default() },
                            },
                        };
                        device.CreateShaderResourceView(&b, Some(&view), at);
                        _source = Some(b);
                    }
                }
            }
            strides.Unmap(0, None);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            // Root views after the user data, by slot then kind, as
            // `Host::root_signature_for` declares them.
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
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == super::super::SLOT_STRIDES => {
                        list.SetComputeRootShaderResourceView(param, strides.GetGPUVirtualAddress())
                    }
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            for (i, case) in cases.iter().enumerate() {
                let mut ud = vec![0u32; dwords];
                for u in &shader.user_data {
                    ud[u.index as usize] = match (u.root, u.slot) {
                        (RootType::Constants, 0) => case[u.dword as usize],
                        (RootType::Table, 1) | (RootType::ResourceHeap, 2) => 0,
                        other => return Err(format!("unexpected user data {other:?}")),
                    };
                }
                list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                list.Dispatch(1, 1, 1);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyBufferRegion(&back, 4 * i as u64, &target, 0, 4);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatches did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let out = std::slice::from_raw_parts(p.cast::<u32>(), cases.len()).to_vec();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    /// [`run`] on the hardware adapter and WARP (those there are), checking
    /// each result with `check(backend, case, result)`.
    fn run_cases(shader: &HostShader, cases: &[[u32; 4]], check: impl FnMut(&str, [u32; 4], u32)) {
        run_cases_with(shader, cases, None, check);
    }

    /// [`run_cases`] with a typed view in the heap ([`Typed`]).
    fn run_cases_with(
        shader: &HostShader,
        cases: &[[u32; 4]],
        typed: Option<Typed>,
        mut check: impl FnMut(&str, [u32; 4], u32),
    ) {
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
            let got = run(&host, shader, cases, typed).unwrap_or_else(|e| panic!("{label}: {e}"));
            for (case, got) in cases.iter().zip(got) {
                check(label, *case, got);
            }
            ran += 1;
        }
        assert!(ran > 0, "no SM 6.6 device");
    }

    /// Codes of the normalized formats sampled below: every code of up to
    /// 10 bits; for 16 bits a stride, the RX 6700 XT's division misses
    /// (257, 261, ...) and the ends.
    fn normalized_codes(bits: u32) -> Vec<u32> {
        if bits <= 10 {
            return (0..1 << bits).collect();
        }
        let edges = [1, 2, 3, 255, 256, 257, 261, 265, 269, 511, 512, 1000, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF];
        (0..=0xFFFF).step_by(257).chain(edges).collect()
    }

    /// A normalized format's ends load as exactly 1.0 and -1.0, the signed
    /// formats' two lowest codes both -1.0.
    #[test]
    fn normalized_buffer_formats_load_their_ends_exactly() {
        // tbuffer_load_format_x; (format, dword stored, value loaded).
        let cases: &[(u8, u32, f32)] = &[
            (1, 0xFF, 1.0),   // 8_UNORM
            (7, 0xFFFF, 1.0), // 16_UNORM
            (2, 0x7F, 1.0),   // 8_SNORM: the top, the one above the lowest, the lowest
            (2, 0x81, -1.0),
            (2, 0x80, -1.0),
            (8, 0x7FFF, 1.0), // 16_SNORM
            (8, 0x8001, -1.0),
            (8, 0x8000, -1.0),
        ];
        for &(format, stored, want) in cases {
            let shader = tbuffer_load_of_v1(0, format);
            run_cases(&shader, &[[stored, 0, 0, 0]], |backend, _, got| {
                assert_eq!(got, want.to_bits(), "{backend}: format {format} of {stored:#x} = {got:#010x}, want {want}");
            });
        }
    }

    /// Every normalized code loads as the float nearest its exact quotient,
    /// as the console's buffer unit converts it, not as the host divides:
    /// unsigned and signed, 8, 10 (the x channel of 2_10_10_10) and 16
    /// bits, the signed formats' two lowest codes -1.0.
    #[test]
    fn normalized_buffer_formats_load_correctly_rounded_quotients() {
        // (format, bits, signed): 8_UNORM, 16_UNORM, 8_SNORM, 16_SNORM,
        // 2_10_10_10_UNORM and _SNORM.
        for (format, bits, signed) in [(1u8, 8u32, false), (7, 16, false), (2, 8, true), (8, 16, true), (50, 10, false), (51, 10, true)] {
            let shader = tbuffer_load_of_v1(0, format);
            let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                // The magnitude's nearest quotient, its sign; the ends 1.0
                // and -1.0 (and the lowest code -1.0 too).
                let (m, d, negative) = if signed {
                    let top = (1i32 << (bits - 1)) - 1;
                    let s = (((a << (32 - bits)) as i32) >> (32 - bits)).max(-top);
                    (s.unsigned_abs(), top as u32, s < 0)
                } else {
                    (a, (1u32 << bits) - 1, false)
                };
                let q = if m == d { 1.0f32.to_bits() } else { super::nearest(m, d) };
                let want = if negative { q | 0x8000_0000 } else { q };
                let sign = if signed { "signed" } else { "unsigned" };
                assert_eq!(got, want, "{backend}: {bits}-bit {sign} normalized {a:#x} loads as {got:#010x}, want {want:#010x}");
            });
        }
    }

    /// A title truncates `x * (2^n - 1)` back to the code it stored (a
    /// material index read from a vertex colour's alpha, as
    /// `v_mul_legacy_f32` by 255.0 then `v_cvt_u32_f32`): every code comes
    /// back as itself, which a quotient one ulp low breaks.
    #[test]
    fn normalized_codes_truncate_back_to_themselves() {
        for (format, bits) in [(1u8, 8u32), (7, 16)] {
            let scale = (((1u32 << bits) - 1) as f32).to_bits();
            let mut body = buffer_store_dword(1, 8, 0).to_vec();
            body.extend(mtbuf(0, 0, 8, format));
            // v_mul_legacy_f32 v0, literal, v0; v_cvt_u32_f32 v0, v0.
            body.extend([0x07 << 25 | 0xFF, scale]);
            body.push(vop1(0x07, 0, vgpr(0)));
            let shader = build_valu_cs(&body);
            let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
            run_cases(&shader, &cases, |backend, [a, ..], got| {
                assert_eq!(got, a, "{backend}: {bits}-bit code {a} comes back as {got}");
            });
        }
    }

    /// The f16 the console's `v_cvt_f16_f32` gives for f32 bits `x` with
    /// MODE's default rounding, worked out apart from the translation:
    /// nearest, ties to even, by exact integer arithmetic on the units of
    /// the half's spacing; f32 denormals read as zero; 65520 and above
    /// infinity; a NaN's payload top, quieted.
    fn half_nearest(x: u32) -> u32 {
        let sign = x >> 16 & 0x8000;
        let a = x & 0x7FFF_FFFF;
        if a > 0x7F80_0000 {
            return sign | 0x7E00 | (a >> 13 & 0x3FF);
        }
        let exp = (a >> 23) as i32;
        if exp == 0 {
            return sign;
        }
        if exp == 0xFF {
            return sign | 0x7C00;
        }
        // |x| = mant * 2^(exp - 150); a half's unit is 2^max(e - 10, -24).
        let mant = u64::from(a & 0x7F_FFFF | 0x80_0000);
        let e = exp - 127;
        let unit = (e - 10).max(-24);
        let drop = unit - (exp - 150);
        let q = if drop <= 0 {
            mant << -drop
        } else if drop >= 64 {
            0
        } else {
            let (q, rest, half) = (mant >> drop, mant & ((1 << drop) - 1), 1u64 << (drop - 1));
            q + u64::from(rest > half || (rest == half && q & 1 == 1))
        };
        // Units of 2^-24 below 2^-14 are the denormal's bits; above, the
        // exponent's base (a count of 2048 is the next exponent's first).
        let h = if unit == -24 { q } else { ((e + 14) as u64) * 1024 + q };
        sign | h.min(0x7C00) as u32
    }

    /// The f32 an f16's bits stand for.
    fn half_value(h: u32) -> f32 {
        let (sign, exp, frac) = (h >> 15 & 1, h >> 10 & 0x1F, h & 0x3FF);
        let v = match exp {
            0 => frac as f32 * (-24f32).exp2(),
            0x1F if frac == 0 => f32::INFINITY,
            0x1F => f32::NAN,
            _ => (1.0 + frac as f32 / 1024.0) * (exp as f32 - 15.0).exp2(),
        };
        if sign == 1 { -v } else { v }
    }

    /// f32 bits around every rounding case of f32 to f16: each half of a
    /// stride (every one below 2^-13, the denormals and the first normals,
    /// and at the top), the midpoints to the next half and one f32 ulp
    /// either side of them, both signs; zeros, f32 denormals, infinities,
    /// NaNs, the overflow edge, and a spread of other bit patterns.
    fn half_rounding_cases() -> Vec<u32> {
        let mut xs = vec![
            0, 1, 0x7F_FFFF, 0x7F80_0000, 0x7FC0_0000, 0x7F80_0001, 0x7FFF_FFFF, 0x7FC1_2345, 0x7F7F_FFFF,
            65504f32.to_bits(), 65519f32.to_bits(), 65519.996f32.to_bits(), 65520f32.to_bits(), 65536f32.to_bits(),
            1e10f32.to_bits(), (-24f32).exp2().to_bits(), (-25f32).exp2().to_bits(), (-26f32).exp2().to_bits(),
            (3.0 * (-25f32).exp2()).to_bits(), (-14f32).exp2().to_bits(), ((-14f32).exp2() - (-25f32).exp2()).to_bits(),
        ];
        for h in (0..0x7C00u32).filter(|&h| h < 0x0800 || h > 0x7B00 || h % 7 == 0) {
            let (lo, hi) = (half_value(h), half_value(h + 1));
            let mid = ((f64::from(lo) + f64::from(hi)) / 2.0) as f32;
            xs.extend([lo.to_bits(), mid.to_bits(), mid.to_bits() + 1, mid.to_bits().saturating_sub(1)]);
        }
        let mut seed = 0x2545_F491u32;
        for _ in 0..4096 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            xs.push(seed);
        }
        let negative: Vec<u32> = xs.iter().map(|x| x ^ 0x8000_0000).collect();
        xs.extend(negative);
        xs
    }

    /// `v_cvt_f16_f32` rounds to nearest, ties to even, as the console does
    /// by default (`Lower::f16_bits_nearest`), for every rounding case.
    #[test]
    fn f32_to_f16_rounds_to_nearest_even_on_the_host() {
        // v_cvt_f16_f32 v0, v1.
        let shader = valu_cs_native16(&[vop1(0x00A, 0, vgpr(1))], false);
        let cases: Vec<[u32; 4]> = half_rounding_cases().into_iter().map(|x| [x, 0, 0, 0]).collect();
        let (mut wrong, mut checked) = (Vec::new(), 0);
        run_cases(&shader, &cases, |backend, [x, ..], got| {
            checked += 1;
            let want = half_nearest(x);
            if got & 0xFFFF != want && wrong.len() < 20 {
                wrong.push(format!("{backend}: {x:#010x} ({}) -> {:#06x}, want {want:#06x}", f32::from_bits(x), got & 0xFFFF));
            }
        });
        assert!(wrong.is_empty(), "f32 to f16:\n{}", wrong.join("\n"));
        assert!(checked >= cases.len(), "{checked} of {} cases checked", cases.len());
        eprintln!("f32 to f16: {checked} results checked ({} cases)", cases.len());
    }

    /// Pairs of normal and zero halves, as a host may flush denormal inputs,
    /// and the ties of an addition.
    fn half_addition_cases() -> Vec<[u32; 4]> {
        let normal = |h: u32| h & 0x7C00 != 0 && h & 0x7C00 != 0x7C00;
        let mut seed = 0x9E37_79B9u32;
        let mut cases = Vec::new();
        while cases.len() < 6000 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let (a, b) = (seed & 0xFFFF, seed >> 16);
            if normal(a) && normal(b) {
                cases.push([a, b, 0, 0]);
            }
        }
        // Ties: 1 + 2^-11 (between 1 and its next half), the largest half
        // plus half its spacing (to infinity), and an exact cancellation.
        cases.extend([[0x3C00, 0x1000, 0, 0], [0x3C01, 0x1000, 0, 0], [0x7BFF, 0x5000, 0, 0], [0x3C00, 0xBC00, 0, 0]]);
        cases
    }

    /// `body` as [`build_valu_cs`] makes it, with f16 narrowing by the host's
    /// `fptrunc` (`native`, `lower::native_f16`) or by the f32 and i32
    /// operations; a native translation declares 16-bit operations (`SFI0`).
    fn valu_cs_native16(body: &[u32], native: bool) -> HostShader {
        let was = lower::TEST_NATIVE_F16.replace(Some(native));
        let shader = build_valu_cs(body);
        lower::TEST_NATIVE_F16.set(was);
        let c = crate::dxbc::Container::parse(&shader.dxil).expect("a container");
        let features = c.part(crate::dxbc::FourCC(*b"SFI0")).map_or(0, |p| u64::from_le_bytes(p.data[..8].try_into().unwrap()));
        assert_eq!(features & 0x4_0000 != 0, native, "Native16BitOps in SFI0: {features:#x}");
        shader
    }

    /// Whether `host` runs native 16-bit shader operations (`D3D12_OPTIONS4`).
    fn native16(host: &Host) -> bool {
        let mut o4 = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
        // SAFETY: a feature query with a valid out pointer of its size.
        unsafe {
            host.device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, (&raw mut o4).cast(), size_of_val(&o4) as u32)
                .is_ok()
                && o4.Native16BitShaderOpsSupported.as_bool()
        }
    }

    /// [`run_cases`] on the backends that run native 16-bit operations (the
    /// others skipped); how many ran.
    fn run_cases_native16(shader: &HostShader, cases: &[[u32; 4]], mut check: impl FnMut(&str, [u32; 4], u32)) -> usize {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        // The card only: native 16-bit narrowing is a hardware host's (AMD's); WARP's own
        // 16-bit products round overflow as if toward zero (65472 x 1.0009766 is 65504).
        for (label, warp) in [("hardware", false)] {
            let host = match device(warp) {
                Ok(host) if native16(&host) => host,
                Ok(_) => {
                    eprintln!("{label}: no native 16-bit operations; skipped");
                    continue;
                }
                Err(e) => {
                    eprintln!("no SM 6.6 {label} device ({e}); skipped");
                    continue;
                }
            };
            let got = run(&host, shader, cases, None).unwrap_or_else(|e| panic!("{label}: {e}"));
            for (case, got) in cases.iter().zip(got) {
                check(label, *case, got);
            }
            ran += 1;
        }
        ran
    }

    /// Halves around every case of 16-bit arithmetic: both zeros, denormals
    /// (the least, the largest, between), the least and largest normals,
    /// ones, values whose sums and products tie, infinities and NaNs (quiet,
    /// signalling, with a payload), both signs.
    fn interesting_halves() -> Vec<u32> {
        let mut hs = vec![
            0x0000, 0x0001, 0x0002, 0x0155, 0x03FF, 0x0400, 0x0401, 0x07FF, 0x1000, 0x3555, 0x3BFF, 0x3C00, 0x3C01,
            0x3E00, 0x4000, 0x4200, 0x5000, 0x57FF, 0x7000, 0x7BFE, 0x7BFF, 0x7C00, 0x7C01, 0x7D55, 0x7E00, 0x7FFF,
        ];
        let negative: Vec<u32> = hs.iter().map(|h| h | 0x8000).collect();
        hs.extend(negative);
        hs
    }

    /// Every pair of [`interesting_halves`] and 8,000 pairs of any halves.
    fn half_pairs() -> Vec<[u32; 4]> {
        let hs = interesting_halves();
        let mut cases: Vec<[u32; 4]> = hs.iter().flat_map(|&a| hs.iter().map(move |&b| [a, b, 0, 0])).collect();
        let mut seed = 0x1234_5679u32;
        for _ in 0..8000 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            cases.push([seed & 0xFFFF, seed >> 16, 0, 0]);
        }
        cases
    }

    /// The VOP2 16-bit operation `op` (`v0 = v1 op v2`) translated with native 16-bit
    /// operations gives the same bits as translated without, on every pair of
    /// [`half_pairs`], on each backend that runs native 16-bit operations; `exact`: and
    /// a sum, difference or product its exact value rounded to nearest even.
    fn native_matches_emulated(op: u32, name: &str, exact: Option<fn(f32, f32) -> f32>) {
        let body = [op << 25 | 2 << 9 | u32::from(vgpr(1))];
        let (emulated, native) = (valu_cs_native16(&body, false), valu_cs_native16(&body, true));
        let cases = half_pairs();
        let mut want = std::collections::HashMap::new();
        run_cases(&emulated, &cases, |backend, [a, b, ..], got| {
            want.insert((backend.to_owned(), a, b), got & 0xFFFF);
        });
        let nan = |h: u32| h & 0x7C00 == 0x7C00 && h & 0x3FF != 0;
        let (mut wrong, mut nans, mut other_nan) = (Vec::new(), 0, 0);
        let ran = run_cases_native16(&native, &cases, |backend, [a, b, ..], got| {
            let got = got & 0xFFFF;
            let emulated = want[&(backend.to_owned(), a, b)];
            // A NaN for a NaN, whatever its payload and quiet bit (the host's 16-bit
            // arithmetic passes a signalling NaN on as it is; the f32 path quiets it).
            if nan(got) && nan(emulated) {
                nans += 1;
                other_nan += usize::from(got != emulated);
                return;
            }
            let reference = exact.map(|f| half_nearest(f(half_value(a), half_value(b)).to_bits()));
            if (got != emulated || reference.is_some_and(|r| got != r)) && wrong.len() < 20 {
                wrong.push(format!("{backend}: {a:#06x}, {b:#06x} -> {got:#06x}, emulated {emulated:#06x}, exact {reference:x?}"));
            }
        });
        assert!(wrong.is_empty(), "native {name}:
{}", wrong.join("
"));
        eprintln!(
            "native {name}: {} pairs on {ran} backends as emulated; {nans} NaN results, {other_nan} with other NaN bits",
            cases.len()
        );
    }

    /// `a * b + c` of three finite halves rounded once to a half, nearest even, by
    /// exact integer arithmetic (units of 2^-48); `None` for a non-finite operand or an
    /// exact zero (its sign is the arithmetic's rule, compared with the f32 path's).
    fn half_fma_exact(a: u32, b: u32, c: u32) -> Option<u32> {
        let units = |h: u32| -> Option<i128> {
            let (sign, exp, frac) = (h >> 15 & 1, h >> 10 & 0x1F, i128::from(h & 0x3FF));
            if exp == 0x1F {
                return None;
            }
            let m = if exp == 0 { frac } else { (frac | 0x400) << (exp - 1) };
            Some(if sign == 1 { -m } else { m })
        };
        let sum = units(a)? * units(b)? + (units(c)? << 24);
        if sum == 0 {
            return None;
        }
        let mag = sum.unsigned_abs();
        let e = 127 - mag.leading_zeros() as i32 - 48;
        let unit = (e - 10).max(-24);
        let shift = (unit + 48) as u32;
        let (q, rest, half) = (mag >> shift, mag & ((1u128 << shift) - 1), 1u128 << (shift - 1));
        let q = q + u128::from(rest > half || (rest == half && q & 1 == 1));
        let h = if unit == -24 { q } else { ((e + 14) as u128) * 1024 + q };
        (if sum < 0 { 0x8000 } else { 0 } | h.min(0x7C00) as u32).into()
    }

    /// The halves of 6,000 triples for multiply-adds: any halves, and products near
    /// a sum's rounding ties (operands with few significant bits).
    fn half_triples() -> Vec<[u32; 3]> {
        let hs = interesting_halves();
        let mut seed = 0x0BAD_5EEDu32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut t = Vec::new();
        for _ in 0..4000 {
            let (x, y) = (next(), next());
            t.push([x & 0xFFFF, x >> 16, y & 0xFFFF]);
        }
        for _ in 0..2000 {
            let (x, y) = (next(), next());
            // Short significands (low bits clear) in a middle exponent range: their
            // products and sums tie often.
            let short = |v: u32| (v & 0x83C0) | 0x3800;
            t.push([short(x & 0xFFFF), short(x >> 16), hs[(y as usize) % hs.len()]]);
        }
        t
    }

    /// A native fused multiply-add of halves (VOP3 `v_fma_f16`, packed `v_pk_fma_f16`
    /// both halves) gives the exact product-sum rounded once, nearest even, on every
    /// finite triple; NaN for NaN and the f32 path's zero signs elsewhere.
    #[test]
    fn native_f16_fma_rounds_once_to_nearest_even() {
        // v_fma_f16 v0, v1, v2, v3.
        let fma = [0xD400_0000 | 0x34B << 16, 259 << 18 | 258 << 9 | 257];
        // v_pk_fma_f16 v0, v1, v2, v3 (op_sel_hi on every source).
        let pk = [0xCC00_0000 | 0x0E << 16 | 1 << 14, 3 << 27 | 259 << 18 | 258 << 9 | 257];
        let triples = half_triples();
        for (body, packed, name) in [(&fma, false, "v_fma_f16"), (&pk, true, "v_pk_fma_f16")] {
            let (emulated, native) = (valu_cs_native16(body, false), valu_cs_native16(body, true));
            // Packed: the low halves of v1..v3 one triple, the high halves the next.
            let cases: Vec<[u32; 4]> = if packed {
                triples
                    .chunks(2)
                    .filter(|p| p.len() == 2)
                    .map(|p| [p[0][0] | p[1][0] << 16, p[0][1] | p[1][1] << 16, p[0][2] | p[1][2] << 16, 0])
                    .collect()
            } else {
                triples.iter().map(|t| [t[0], t[1], t[2], 0]).collect()
            };
            let mut want = std::collections::HashMap::new();
            run_cases(&emulated, &cases, |backend, case, got| {
                want.insert((backend.to_owned(), case), got);
            });
            let nan = |h: u32| h & 0x7C00 == 0x7C00 && h & 0x3FF != 0;
            let (mut wrong, mut checked, mut emulated_off) = (Vec::new(), 0, 0);
            let ran = run_cases_native16(&native, &cases, |backend, case, got| {
                let emu = want[&(backend.to_owned(), case)];
                for half in 0..if packed { 2 } else { 1 } {
                    let at = |w: u32| w >> (16 * half) & 0xFFFF;
                    let (g, e) = (at(got), at(emu));
                    let (a, b, c) = (at(case[0]), at(case[1]), at(case[2]));
                    checked += 1;
                    let ok = match half_fma_exact(a, b, c) {
                        Some(r) => {
                            emulated_off += usize::from(e != r);
                            g == r
                        }
                        None => g == e || nan(g) && nan(e),
                    };
                    if !ok && wrong.len() < 20 {
                        wrong.push(format!(
                            "{backend}: {a:#06x} * {b:#06x} + {c:#06x} -> {g:#06x}, emulated {e:#06x}, exact {:x?}",
                            half_fma_exact(a, b, c)
                        ));
                    }
                }
            });
            assert!(wrong.is_empty(), "native {name}:\n{}", wrong.join("\n"));
            eprintln!("native {name}: {checked} results on {ran} backends exact; the f32 path is off on {emulated_off}");
        }
    }

    /// Packed native sums and products (`v_pk_add_f16`, `v_pk_mul_f16`) and packed
    /// maximum and minimum narrowed exactly give the f32 path's bits, both halves.
    #[test]
    fn native_packed_f16_matches_the_emulated_one() {
        let pairs = half_pairs();
        let cases: Vec<[u32; 4]> = pairs
            .chunks(2)
            .filter(|p| p.len() == 2)
            .map(|p| [p[0][0] | p[1][0] << 16, p[0][1] | p[1][1] << 16, 0, 0])
            .collect();
        let nan = |h: u32| h & 0x7C00 == 0x7C00 && h & 0x3FF != 0;
        for (op, name) in [(0x0F, "v_pk_add_f16"), (0x10, "v_pk_mul_f16"), (0x11, "v_pk_min_f16"), (0x12, "v_pk_max_f16")] {
            let body = [0xCC00_0000 | op << 16 | 1 << 14, 3 << 27 | 258 << 9 | 257];
            let (emulated, native) = (valu_cs_native16(&body, false), valu_cs_native16(&body, true));
            let mut want = std::collections::HashMap::new();
            run_cases(&emulated, &cases, |backend, case, got| {
                want.insert((backend.to_owned(), case), got);
            });
            let mut wrong = Vec::new();
            let ran = run_cases_native16(&native, &cases, |backend, case, got| {
                let emu = want[&(backend.to_owned(), case)];
                for half in 0..2 {
                    let (g, e) = (got >> (16 * half) & 0xFFFF, emu >> (16 * half) & 0xFFFF);
                    if g != e && !(nan(g) && nan(e)) && wrong.len() < 20 {
                        wrong.push(format!("{backend}: {case:x?} half {half} -> {g:#06x}, emulated {e:#06x}"));
                    }
                }
            });
            assert!(wrong.is_empty(), "native {name}:\n{}", wrong.join("\n"));
            eprintln!("native {name}: {} words on {ran} backends as emulated", cases.len());
        }
    }

    /// `body` translated with native 16-bit operations gives the bits it gives without,
    /// on every case (both halves of `v0` with `packed`), a NaN for a NaN.
    fn native_body_matches_emulated(body: &[u32], cases: &[[u32; 4]], packed: bool, name: &str) {
        let (emulated, native) = (valu_cs_native16(body, false), valu_cs_native16(body, true));
        let mut want = std::collections::HashMap::new();
        run_cases(&emulated, cases, |backend, case, got| {
            want.insert((backend.to_owned(), case), got);
        });
        let nan = |h: u32| h & 0x7C00 == 0x7C00 && h & 0x3FF != 0;
        let mut wrong = Vec::new();
        let ran = run_cases_native16(&native, cases, |backend, case, got| {
            let emu = want[&(backend.to_owned(), case)];
            for half in 0..if packed { 2 } else { 1 } {
                let (g, e) = (got >> (16 * half) & 0xFFFF, emu >> (16 * half) & 0xFFFF);
                if g != e && !(nan(g) && nan(e)) && wrong.len() < 20 {
                    wrong.push(format!("{backend}: {case:x?} half {half} -> {g:#06x}, emulated {e:#06x}"));
                }
            }
        });
        assert!(wrong.is_empty(), "native {name}:\n{}", wrong.join("\n"));
        eprintln!("native {name}: {} cases on {ran} backends as emulated", cases.len());
    }

    /// Clamped native sums, products and multiply-adds, and the three-way maximum,
    /// minimum and median narrowed exactly, give the f32 path's bits.
    #[test]
    fn native_f16_clamped_and_three_way_match_the_emulated_ones() {
        let pairs: Vec<[u32; 4]> = half_pairs();
        let triples: Vec<[u32; 4]> = half_triples().iter().map(|t| [t[0], t[1], t[2], 0]).collect();
        let packed: Vec<[u32; 4]> = triples
            .chunks(2)
            .filter(|p| p.len() == 2)
            .map(|p| [p[0][0] | p[1][0] << 16, p[0][1] | p[1][1] << 16, p[0][2] | p[1][2] << 16, 0])
            .collect();
        // VOP3 (clamp: bit 15): v_mul_f16 v0, v1, v2 clamp; v_fma_f16 v0, v1, v2, v3 clamp.
        let vop3 = |op: u32, clamp: bool, srcs: u32| [0xD400_0000 | op << 16 | u32::from(clamp) << 15, srcs];
        let two = 258 << 9 | 257;
        let three = 259 << 18 | two;
        native_body_matches_emulated(&vop3(0x135, true, two), &pairs, false, "v_mul_f16 clamp");
        native_body_matches_emulated(&vop3(0x34B, true, three), &triples, false, "v_fma_f16 clamp");
        native_body_matches_emulated(&vop3(0x357, false, three), &triples, false, "v_med3_f16");
        native_body_matches_emulated(&vop3(0x354, false, three), &triples, false, "v_max3_f16");
        native_body_matches_emulated(&vop3(0x351, true, three), &triples, false, "v_min3_f16 clamp");
        // VOP3P with clamp: v_pk_fma_f16, v_pk_mul_f16.
        let pk = |op: u32, srcs: u32| [0xCC00_0000 | op << 16 | 1 << 15 | 1 << 14, 3 << 27 | srcs];
        native_body_matches_emulated(&pk(0x0E, three), &packed, true, "v_pk_fma_f16 clamp");
        native_body_matches_emulated(&pk(0x10, two), &packed, true, "v_pk_mul_f16 clamp");
    }

    #[test]
    fn native_f16_addition_matches_the_emulated_one() {
        native_matches_emulated(0x032, "v_add_f16", Some(|a, b| a + b));
    }

    #[test]
    fn native_f16_subtraction_matches_the_emulated_one() {
        native_matches_emulated(0x033, "v_sub_f16", Some(|a, b| a - b));
        native_matches_emulated(0x034, "v_subrev_f16", Some(|a, b| b - a));
    }

    #[test]
    fn native_f16_product_matches_the_emulated_one() {
        native_matches_emulated(0x035, "v_mul_f16", Some(|a, b| a * b));
    }

    #[test]
    fn native_f16_max_and_min_match_the_emulated_ones() {
        native_matches_emulated(0x039, "v_max_f16", None);
        native_matches_emulated(0x03a, "v_min_f16", None);
    }

    /// `v_add_f16` of two halves gives the sum rounded to a half, nearest
    /// even (the f32 sum of two halves is exact, so rounding it once is the
    /// console's rounding of the exact sum). Normal and zero halves, as a
    /// host may flush denormal inputs.
    #[test]
    fn f16_addition_rounds_its_sum_to_nearest_even_on_the_host() {
        // v_add_f16 v0, v1, v2.
        let shader = valu_cs_native16(&[0x032 << 25 | 2 << 9 | u32::from(vgpr(1))], false);
        let cases = half_addition_cases();
        let mut wrong = Vec::new();
        run_cases(&shader, &cases, |backend, [a, b, ..], got| {
            let want = half_nearest((half_value(a) + half_value(b)).to_bits());
            if got & 0xFFFF != want && wrong.len() < 20 {
                wrong.push(format!("{backend}: {a:#06x} + {b:#06x} -> {:#06x}, want {want:#06x}", got & 0xFFFF));
            }
        });
        assert!(wrong.is_empty(), "f16 addition:\n{}", wrong.join("\n"));
    }

    /// d16 data through a typed view the program picks from the view heap,
    /// as the face network keeps its tensors (`R16G16B16A16_UINT`): stored
    /// (`buffer_store_format_d16_xyzw` at element 0 of the unordered view at
    /// slot 1, then the memory read back raw) and loaded
    /// (`buffer_load_format_d16_xyzw` of the view at slot 2), each channel's
    /// 16 bits through a view of an integer format, unsigned or signed, as
    /// they are; through a float view (`R16G16B16A16_FLOAT`) halves, as
    /// before.
    #[test]
    fn d16_data_of_integer_views_picked_from_the_heap_keeps_its_bits() {
        use super::super::{VIEW_INTEGER, VIEW_SIGNED};
        // s7 = 0, the heap address's high half; v_mov_b32 v5, 0: element 0;
        // s[12:15] the descriptor at byte s3 of the view heap.
        let program = |access: [u32; 2], out: [u32; 2]| {
            let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 128)];
            body.extend(s_load_dwordx4_at(12, 6, 3));
            body.extend(access);
            body.extend(out);
            build_cs(&body, true)
        };
        // buffer_store_format_d16_xyzw v[1:2], v5, s[12:15] idxen, then
        // buffer_load_dword v0, off, s[8:11] offset:64 / 68.
        let store = mubuf(0x87, 1, 5, 12, true, 0);
        let stores = [mubuf(0x0C, 0, 0, 8, false, 64), mubuf(0x0C, 0, 0, 8, false, 68)];
        // buffer_load_format_d16_xyzw v[6:7], v5, s[12:15] idxen, then
        // v_mov_b32 v0, v6 / v7 (and once more, for two words).
        let load = mubuf(0x83, 6, 5, 12, true, 0);
        let loads = [6, 7].map(|r| [vop1(0x001, 0, vgpr(r)), vop1(0x001, 0, vgpr(r))]);
        // (format, the table's dword, two dwords of data)
        let views = [
            (DXGI_FORMAT_R16G16B16A16_UINT, 8 | VIEW_INTEGER, [0xBEEF_1234u32, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_SINT, 8 | VIEW_INTEGER | VIEW_SIGNED, [0xBEEF_1234, 0x8001_7FFF]),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, 8, [0x4000_3C00, 0x3555_C200]),
        ];
        let mut wrong = Vec::new();
        for (format, stride, data) in views {
            for k in 0..2 {
                for (what, slot, access, out, read) in [
                    ("stored", 1u32, store, stores[k], None),
                    ("loaded", 2, load, loads[k], Some(data)),
                ] {
                    let typed = Typed { slot, format, stride, read };
                    let case = [data[0], data[1], 0, 32 * slot];
                    run_cases_with(&program(access, out), &[case], Some(typed), |backend, _, got| {
                        let want = data[k];
                        if got != want {
                            wrong.push(format!(
                                "{backend}: {format:?} ({stride:#x}), dword {k} {what}: {got:#010x}, want {want:#010x}"
                            ));
                        }
                    });
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    const VCC_LO: u32 = 106;
    const EXEC_LO: u32 = 126;
    /// VOPC `v_cmp_eq_u32 vcc_lo, k, v0` (`k` an inline constant 0..=64; v0: the thread's id).
    const fn v_cmp_eq_v0(k: u32) -> u32 {
        0x7C00_0000 | 0xC2 << 17 | (128 + k)
    }
    /// SOP1 `s_and_saveexec_b32 s<sdst>, vcc_lo`.
    const fn s_and_saveexec_vcc(sdst: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x3C << 8 | VCC_LO
    }
    /// SOP2 `s_or_b32 exec_lo, exec_lo, s<s>`.
    const fn s_or_exec(s: u32) -> u32 {
        0x8000_0000 | 0x10 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
    }
    /// SOPP `s_cbranch_execz` `skip` dwords ahead of the next instruction.
    const fn s_cbranch_execz(skip: u32) -> u32 {
        0xBF80_0000 | 8 << 16 | skip
    }

    /// SOP1 `s_and_saveexec_b64 s[sdst:sdst+1], vcc`.
    const fn s_and_saveexec_vcc64(sdst: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | 0x24 << 8 | VCC_LO
    }
    /// SOP2 `s_or_b64 exec, exec, s[s:s+1]`.
    const fn s_or_exec64(s: u32) -> u32 {
        0x8000_0000 | 0x11 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
    }

    /// The heap handles (`(sampler, nonuniform)`) that translating `body` (a wave64 program
    /// with `wave64`) in a group of `threads` as `emit` does makes, and how many branches it
    /// took wave-wide. `host_wave32`: on a host whose widest wave is 32 lanes.
    fn translated(body: &[u32], threads: u32, wave64: bool, host_wave32: bool) -> (Vec<(bool, bool)>, usize) {
        super::super::shader::HEAP_HANDLES.with(|h| h.borrow_mut().clear());
        super::super::WIDENED.set(0);
        let was = lower::TEST_HOST_WAVE32.replace(Some(host_wave32));
        build_cs_with(body, false, [threads, 1, 1], wave64, true);
        lower::TEST_HOST_WAVE32.set(was);
        let handles = super::super::shader::HEAP_HANDLES.with(|h| h.take());
        assert!(!handles.is_empty(), "no heap handle made");
        (handles, super::super::WIDENED.get())
    }

    /// [`translated`] for a wave32 program in a group of 32 threads.
    fn handles_of(body: &[u32]) -> (Vec<(bool, bool)>, usize) {
        translated(body, 32, false, false)
    }

    fn all_uniform(handles: &[(bool, bool)]) -> bool {
        handles.iter().all(|&(_, nonuniform)| !nonuniform)
    }

    fn all_non_uniform(handles: &[(bool, bool)]) -> bool {
        handles.iter().all(|&(_, nonuniform)| nonuniform)
    }

    /// A descriptor loaded again in a region that lanes skip on their own (`s_and_saveexec`
    /// of a per-lane compare, `s_cbranch_execz`), used after the join: a phi of two edges,
    /// the skip's and the region's.
    fn per_lane_skip() -> Vec<u32> {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec(20));
        body
    }

    /// [`per_lane_skip`] in wave64 form (`s_and_saveexec_b64`, `s_or_b64 exec`).
    fn per_lane_skip64() -> Vec<u32> {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc64(20), s_cbranch_execz(2)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec64(20));
        body
    }

    /// [`per_lane_skip`]: the descriptor phi joins the skip's edge and the region's. On the
    /// console the region's scalar load runs once for the wave; the lowering asks for the skip
    /// to be the wave's, the retry takes that one branch wave-wide, and the joined descriptor
    /// is the wave's one, a uniform handle.
    #[test]
    fn a_descriptor_joined_from_two_edges_after_a_per_lane_skip_takes_the_skip_wave_wide() {
        let (handles, widened) = handles_of(&per_lane_skip());
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// Per-lane skips one inside the other, each loading the descriptor: both taken
    /// wave-wide, uniform.
    #[test]
    fn a_descriptor_joined_after_nested_per_lane_skips_takes_both_wave_wide() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(8)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([v_cmp_eq_v0(1), s_and_saveexec_vcc(21), s_cbranch_execz(2)]);
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([s_or_exec(21), s_or_exec(20)]);
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 2, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A wave32 program on a wave32 host in a group of four waves: each console wave is a
    /// host wave, so the skip is taken wave-wide whatever the group.
    #[test]
    fn a_wave32_join_on_a_wave32_host_takes_the_skip_wave_wide_in_any_group() {
        let (handles, widened) = translated(&per_lane_skip(), 128, false, true);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A wave64 program on a host of 64-lane waves: the console wave is the host's, the skip
    /// is taken wave-wide.
    #[test]
    fn a_wave64_join_on_a_wave64_host_takes_the_skip_wave_wide() {
        let (handles, widened) = translated(&per_lane_skip64(), 128, true, false);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A wave64 program on a wave32 host, in a group of one console wave and of two: each
    /// console wave is two host waves, and such programs go through the forms of their own
    /// (`emit_forms`), so the skip is not taken wave-wide. Each lane keeps its own descriptor
    /// (non-uniform), nothing is asked of the retry, and the program is still translated.
    #[test]
    fn a_wave64_join_split_across_wave32_halves_falls_back_to_non_uniform() {
        for threads in [64, 128] {
            let (handles, widened) = translated(&per_lane_skip64(), threads, true, true);
            assert_eq!(widened, 0, "{threads} threads: {handles:?}");
            assert!(all_non_uniform(&handles), "{threads} threads: {handles:?}");
        }
    }

    /// On an AMD host the skip is not taken wave-wide (AMD's shader compiler crashes on the
    /// widened form, larp-amd #348): in a wave32 program and in a wave64 one on a host of
    /// 64-lane waves, each lane keeps its own descriptor (non-uniform), and the program is
    /// still translated.
    #[test]
    fn a_join_on_an_amd_host_falls_back_to_non_uniform() {
        let was = lower::TEST_HOST_AMD.replace(Some(true));
        let wave32 = handles_of(&per_lane_skip());
        let wave64 = translated(&per_lane_skip64(), 128, true, false);
        lower::TEST_HOST_AMD.set(was);
        for (handles, widened) in [wave32, wave64] {
            assert_eq!(widened, 0, "{handles:?}");
            assert!(all_non_uniform(&handles), "{handles:?}");
        }
    }

    /// [`per_lane_skip`] where the skip is not taken wave-wide (the form after the retry
    /// failed): each lane's own descriptor, a non-uniform handle, and still a translation.
    #[test]
    fn a_descriptor_joined_after_a_skip_left_per_lane_falls_back_to_non_uniform() {
        let (handles, widened) = lower::with_split_joins(|| handles_of(&per_lane_skip()));
        assert_eq!(widened, 0, "{handles:?}");
        assert!(all_non_uniform(&handles), "{handles:?}");
    }

    /// The same join after a branch on SCC of a scalar compare: the whole wave goes one way;
    /// uniform, nothing asked.
    #[test]
    fn a_descriptor_joined_after_a_scalar_branch_stays_uniform() {
        let mut body = vec![
            // s_cmp_eq_u32 s0, 0
            0xBF00_0000 | 0x06 << 16 | 128 << 8,
            // s_cbranch_scc0 over the load
            0xBF80_0000 | 4 << 16 | 2,
        ];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 0, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// [`per_lane_skip`] with another scalar the region writes (`s12`) read past the join: with
    /// the skip the wave's, every lane holds the wave's `s12` as on the console; uniform.
    #[test]
    fn a_descriptor_joined_beside_another_escaping_scalar_is_uniform_once_the_skip_is_the_waves() {
        let mut body = vec![s_mov_b32(12, 128), v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(3)];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.extend([s_mov_b32(12, 133), s_or_exec(20), vop1(0x001, 0, sgpr(12))]);
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// [`per_lane_skip`] taken by `s_cbranch_execnz` (the region runs only when no lane is left
    /// in the mask): wave-wide too, uniform.
    #[test]
    fn a_descriptor_joined_after_an_execnz_skip_is_uniform_once_the_skip_is_the_waves() {
        let mut body = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), 0xBF80_0000 | 9 << 16 | 2];
        body.extend_from_slice(&s_load_dwordx4(8, 4));
        body.push(s_or_exec(20));
        let (handles, widened) = handles_of(&body);
        assert_eq!(widened, 1, "{handles:?}");
        assert!(all_uniform(&handles), "{handles:?}");
    }

    /// A one-group console compute program of 32 threads (wave32) with two raw buffer views in
    /// its table, at table bytes 0 and 32 (`s4` the table, `s0..s3` root constants): `s[8:11]`
    /// holds the first view's descriptor, then `body` runs. Translated as `emit` does, and
    /// validated where `dxil.dll` is.
    fn build_two_view_cs(body: &[u32]) -> HostShader {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.extend_from_slice(body);
        words.push(S_ENDPGM);
        let used = |at: u32| UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: at,
            lower_bound: at / 8,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
            ],
            used: vec![used(0), used(8)],
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [32, 1, 1] }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        // (as `emit` translates it, its retries included)
        let c = crate::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
        let shader = super::super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    }

    /// A device as [`device`] makes it, with the debug layer and GPU-based validation on when
    /// `LARP_TEST_GBV` is set.
    fn checked_device(warp: bool) -> Result<Host, String> {
        if std::env::var_os("LARP_TEST_GBV").is_some() {
            // SAFETY: a plain D3D12 call with a valid out pointer, before any device is made.
            unsafe {
                let mut debug: Option<ID3D12Debug1> = None;
                if D3D12GetDebugInterface(&mut debug).is_ok()
                    && let Some(d) = debug
                {
                    d.EnableDebugLayer();
                    d.SetEnableGPUBasedValidation(true);
                }
            }
        }
        device(warp)
    }

    /// The debug layer's stored messages on `host`'s device (none without it).
    fn debug_messages(host: &Host) -> Vec<String> {
        let Ok(queue) = host.device.cast::<ID3D12InfoQueue>() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        // SAFETY: the message is read into a buffer of the length the queue reports.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut len = 0usize;
                let _ = queue.GetMessage(i, None, &mut len);
                let mut buffer = vec![0u64; len.div_ceil(8)];
                let m = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(m), &mut len).is_ok() {
                    let m = &*m;
                    let b = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength.saturating_sub(1));
                    out.push(String::from_utf8_lossy(b).into_owned());
                }
            }
        }
        out
    }

    /// Runs `shader` (from [`build_two_view_cs`]) as one group of 32 threads on `host`, the
    /// table's first view the raw buffer view of bytes 0..256 of a buffer (heap slot 0), the
    /// second that of bytes 256..512 (slot 1); the table's list (t252) names them. The buffer's
    /// 128 dwords after the run.
    fn run_two_views(host: &Host, shader: &HostShader) -> Result<Vec<u32>, String> {
        let (root, pso) = host.compute_pipeline(shader)?;
        let device = &host.device;
        // SAFETY: D3D12 calls on live objects with valid descriptions; the list's resources
        // outlive its execution (waited for below).
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .map_err(|e| e.to_string())?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(|e| e.to_string())?;
            let target = buffer(device, 512, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(device, 512, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| e.to_string())?;
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            for k in 0..2u64 {
                let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 64 * k,
                            NumElements: 64,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k as usize * step };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), at);
            }
            // the table's list: the descriptor at table byte b is the view at the slot in dword b / 32
            let lists = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            lists.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            std::ptr::write_bytes(p.cast::<u8>(), 0, 256);
            p.cast::<u32>().add(1).write(1);
            lists.Unmap(0, None);
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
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
            for (k, &(slot, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match kind {
                    0 => list.SetComputeRootConstantBufferView(param, zero_va),
                    1 if slot == super::super::SLOT_TABLES => list.SetComputeRootShaderResourceView(param, lists.GetGPUVirtualAddress()),
                    1 => list.SetComputeRootShaderResourceView(param, zero_va),
                    _ => {
                        let b = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        list.SetComputeRootUnorderedAccessView(param, b.GetGPUVirtualAddress());
                        scratch.push(b);
                    }
                }
            }
            let dwords = shader.user_data_dwords().max(1) as usize;
            let mut ud = vec![0u32; dwords];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Constants, 0) | (RootType::Table, 1) => 0,
                    other => return Err(format!("unexpected user data {other:?}")),
                };
            }
            list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&back, 0, &target, 0, 512);
            list.Close().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
            queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {e}"));
                }
                if start.elapsed().as_secs() > 60 {
                    return Err("the dispatch did not complete".to_owned());
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
            let out = std::slice::from_raw_parts(p.cast::<u32>(), 128).to_vec();
            back.Unmap(0, None);
            Ok(out)
        }
    }

    /// Lanes 0..7 of a wave of 32 load the table's second descriptor in a region the others
    /// skip (`s_and_saveexec` of `v_cmp_gt_u32 8, v0`, `s_cbranch_execz`), and after the join
    /// every lane stores 1 at byte `4 * (lane + 1)` through `s[8:11]`. On the console the
    /// region's scalar load runs once for the wave, so every lane stores through the second
    /// view. Per backend (hardware, WARP): the view each lane stored through.
    #[test]
    fn lanes_that_skipped_a_region_store_through_the_descriptor_it_loaded() {
        const VCC_LO: u32 = 106;
        const EXEC_LO: u32 = 126;
        let body = [
            // v_cmp_gt_u32 vcc_lo, 8, v0
            0x7C00_0000 | 0xC4 << 17 | (128 + 8),
            // s_mov_b32 s13, 32
            s_mov_b32(13, 128 + 32),
            // s_and_saveexec_b32 s20, vcc_lo
            0xBE80_0000 | 20 << 16 | 0x3C << 8 | VCC_LO,
            // s_cbranch_execz over the load
            0xBF80_0000 | 8 << 16 | 2,
            // s_load_dwordx4 s[8:11], s[4:5], s13 (the table's second descriptor)
            s_load_dwordx4_at(8, 4, 13)[0],
            s_load_dwordx4_at(8, 4, 13)[1],
            // s_or_b32 exec_lo, exec_lo, s20
            0x8000_0000 | 0x10 << 23 | EXEC_LO << 16 | 20 << 8 | EXEC_LO,
            // v_lshlrev_b32 v1, 2, v0; v_add_nc_u32 v1, 4, v1; v_mov_b32 v2, 1
            0x1A << 25 | 1 << 17 | (128 + 2), // (vsrc1 v0: 0 in bits 9..17)
            0x25 << 25 | 1 << 17 | 1 << 9 | (128 + 4),
            vop1(0x001, 2, 128 + 1),
            // buffer_store_dword v2, v1, s[8:11], 0 offen
            0x38 << 26 | 0x1C << 18 | 1 << 12,
            0x80 << 24 | (8 >> 2) << 16 | 2 << 8 | 1,
        ];
        let shader = build_two_view_cs(&body);
        let mut wrong = Vec::new();
        for (backend, warp) in [("hardware", false), ("WARP", true)] {
            let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
            let Ok(host) = checked_device(warp) else {
                eprintln!("{backend}: no device");
                continue;
            };
            // (WARP's waves are not of 32 lanes: a pipeline that keeps the console's wave of 32
            // is refused there)
            if let Err(e) = host.compute_pipeline(&shader) {
                eprintln!("{backend}: no pipeline: {e}");
                continue;
            }
            let got = run_two_views(&host, &shader);
            for m in debug_messages(&host) {
                eprintln!("{backend} debug layer: {m}");
            }
            let words = match got {
                Ok(words) => words,
                Err(e) => panic!("{backend}: {e}"),
            };
            let by: Vec<char> = (0..32)
                .map(|lane| match (words[lane + 1], words[64 + lane + 1]) {
                    (0, 1) => 'B',
                    (1, 0) => 'A',
                    (0, 0) => '-',
                    _ => '?',
                })
                .collect();
            let by: String = by.into_iter().collect();
            eprintln!("{backend}: lanes 0..31 stored through {by}");
            if by != "B".repeat(32) {
                wrong.push(format!("{backend}: a lane that skipped the region stored through another view: {by}"));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// MUBUF `buffer_atomic_add` (0x32) or `buffer_atomic_cmpswap` (0x31)
    /// `vdata, vaddr, s[srsrc:srsrc+3], 0 [idxen]`, returning the memory's
    /// value with `glc`.
    const fn buffer_atomic(op: u8, vdata: u8, vaddr: u8, srsrc: u8, idxen: bool, glc: bool) -> [u32; 2] {
        let [w0, w1] = mubuf(op, vdata, vaddr, srsrc, idxen, 0);
        [w0 | (glc as u32) << 14, w1]
    }

    /// A buffer atomic (`op`) through a view picked from the heap, at
    /// element 1 of the slot in root constant 3, or at byte 0 of the
    /// table's raw view (`heap` false): the `dx.op` calls and handles it
    /// emits.
    fn atomic_ops(op: u8, heap: bool) -> Vec<String> {
        // s7 = 0 (the heap's high dword), v5 = 1 (the element), v0 = 7, v1 = 3.
        let mut body = vec![s_mov_b32(7, 0x80), vop1(0x001, 5, 129), vop1(0x001, 0, 135), vop1(0x001, 1, 131)];
        let srsrc = if heap {
            body.extend(s_load_dwordx4_at(12, 6, 3));
            12
        } else {
            8
        };
        body.extend(buffer_atomic(op, 0, 5, srsrc, heap, true));
        let (_, ops) = super::super::shader::recording(|| build_cs(&body, heap));
        ops
    }

    fn after<'a>(ops: &'a [String], handle: &str) -> Vec<&'a str> {
        let at = ops.iter().position(|o| o == handle).unwrap_or_else(|| panic!("no {handle} in {ops:?}"));
        ops[at + 1..].iter().map(String::as_str).collect()
    }

    /// An atomic through a view the program picks from the heap is a typed
    /// one at the element where the host's table marks the slot's view as
    /// one of a 32-bit integer format (a typed view on the host, unsigned
    /// or signed as the table says), raw
    /// elsewhere; one through the table's view stays raw alone.
    #[test]
    fn heap_atomics_go_typed_through_integer_views_and_raw_elsewhere() {
        for (op, name) in [(0x32, "atomicBinOp.i32"), (0x31, "atomicCompareExchange.i32")] {
            let ops = atomic_ops(op, true);
            for handle in ["handle 0x100a 0x105", "handle 0x100a 0x104"] {
                let typed = after(&ops, handle);
                assert_eq!(typed.iter().find(|o| o.starts_with("atomic")), Some(&name), "{handle}: {ops:?}");
            }
            assert_eq!(ops.iter().filter(|o| *o == name).count(), 3, "two typed and a raw {name}: {ops:?}");
            assert!(ops.iter().any(|o| o == "handle 0x100b 0x0"), "the raw handle: {ops:?}");

            let ops = atomic_ops(op, false);
            assert!(!ops.iter().any(|o| o.starts_with("handle 0x100a")), "no typed handle: {ops:?}");
            assert_eq!(ops.iter().filter(|o| *o == name).count(), 1, "{ops:?}");
        }
    }

    /// SMEM `s_buffer_load_dword{,x2,x4,x8,x16} s[dst..], s[base:base+3], s<soffset> offset:imm`
    /// (`op`: 0x08=x1, 0x09=x2, 0x0a=x4, 0x0b=x8, 0x0c=x16; `soffset`: 125 for NULL).
    const fn s_buffer_load(op: u8, dst: u8, base: u8, soffset: u8, offset: u32) -> [u32; 2] {
        [
            0x3D << 26 | (op as u32) << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            (soffset as u32) << 25 | (offset & 0x1F_FFFF),
        ]
    }

    /// Builds a 1-thread compute shader with table entry 0 as a raw UAV
    /// (`s[8:11]`) and table entry 1 (`byte offset 32`) as `read_kind`
    /// (`s[12:15]`), loading `count` dwords via `s_buffer_load` (`op`) at byte
    /// offset `s0` into `s[16..16+count]` and storing all `count` dwords to
    /// bytes `0..4*count` of the UAV.
    fn build_sbuffer_load_cs(op: u8, count: u8, read_kind: ResourceType) -> (HostShader, Vec<String>) {
        let mut words = vec![
            // s5 = 0 (table high dword), s6 = 32 (entry 1 byte offset)
            s_mov_b32(5, 0x80),
            s_mov_b32(6, 128 + 32),
        ];
        // s[8:11] = table[0] (UAV), s[12:15] = table[1] (SRV or CBV)
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.extend_from_slice(&s_load_dwordx4_at(12, 4, 6));
        // s[16..16+count] = s_buffer_load(s[12:15], soffset=s0, offset=0)
        words.extend_from_slice(&s_buffer_load(op, 16, 12, 0, 0));
        for k in 0..count {
            words.push(vop1(0x001, 0, sgpr(16 + k)));
            words.extend_from_slice(&buffer_store_dword(0, 8, 4 * u16::from(k)));
        }
        words.push(S_ENDPGM);
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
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
            used: vec![
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
                UsedResource {
                    kind: read_kind,
                    root: RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let (l, ops) = super::super::shader::recording(|| {
            lower::lower(&lower::Parts {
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
            .expect("lower")
        });
        let shader = HostShader {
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
        };
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        (shader, ops)
    }

    #[test]
    fn s_buffer_load_vectorizes_srv_and_dynamic_cbv_into_wide_raw_loads() {
        let count_raw_loads = |op: u8, count: u8, kind: ResourceType| -> usize {
            let (_, ops) = build_sbuffer_load_cs(op, count, kind);
            ops.iter().filter(|o| o.as_str() == "rawBufferLoad.f32").count()
        };
        // Relative to x1 (1 data rawBufferLoad), x2 and x4 still emit 1 data
        // rawBufferLoad (mask 3 / 15), x8 emits 2 (+1), and x16 emits 4 (+3).
        let srv_x1 = count_raw_loads(0x08, 1, ResourceType::Srv);
        assert_eq!(count_raw_loads(0x09, 2, ResourceType::Srv), srv_x1, "s_buffer_load_dwordx2 SRV");
        assert_eq!(count_raw_loads(0x0a, 4, ResourceType::Srv), srv_x1, "s_buffer_load_dwordx4 SRV");
        assert_eq!(count_raw_loads(0x0b, 8, ResourceType::Srv), srv_x1 + 1, "s_buffer_load_dwordx8 SRV");
        assert_eq!(count_raw_loads(0x0c, 16, ResourceType::Srv), srv_x1 + 3, "s_buffer_load_dwordx16 SRV");

        // Dynamic-offset table CBV vectorizes identically in 4-dword chunks.
        let cbv_x1 = count_raw_loads(0x08, 1, ResourceType::Cbv);
        assert_eq!(count_raw_loads(0x09, 2, ResourceType::Cbv), cbv_x1, "s_buffer_load_dwordx2 CBV");
        assert_eq!(count_raw_loads(0x0a, 4, ResourceType::Cbv), cbv_x1, "s_buffer_load_dwordx4 CBV");
        assert_eq!(count_raw_loads(0x0b, 8, ResourceType::Cbv), cbv_x1 + 1, "s_buffer_load_dwordx8 CBV");
    }

    #[test]
    fn s_buffer_load_vector_loads_match_d3d12_for_aligned_and_partial_oob() {
        let src_words: [u32; 6] = [
            0x1122_3344,
            0x5566_7788,
            0x99AA_BBCC,
            0xDDEE_FF00,
            0x1357_9BDF,
            0x2468_ACE0,
        ];
        let (shader_x4, _) = build_sbuffer_load_cs(0x0a, 4, ResourceType::Srv);
        let (shader_x8, _) = build_sbuffer_load_cs(0x0b, 8, ResourceType::Srv);

        let run_case = |host: &Host, shader: &HostShader, byte_offset: u32, out_dwords: usize| -> Result<Vec<u32>, String> {
            let (root, pso) = host.compute_pipeline(shader)?;
            let device = &host.device;
            // SAFETY: D3D12 calls on live objects with valid descriptions;
            // resources outlive execution (fenced before readback).
            unsafe {
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .map_err(|e| e.to_string())?;
                let alloc: ID3D12CommandAllocator =
                    device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(|e| e.to_string())?;
                let target = buffer(device, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                let src = buffer(device, 24, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                let lists = buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
                let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
                let back = buffer(device, (4 * out_dwords) as u64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

                let mut p = std::ptr::null_mut();
                src.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
                std::ptr::copy_nonoverlapping(src_words.as_ptr(), p.cast::<u32>(), src_words.len());
                src.Unmap(0, None);

                let mut lp = std::ptr::null_mut();
                lists.Map(0, None, Some(&mut lp)).map_err(|e| e.to_string())?;
                std::ptr::write_bytes(lp.cast::<u8>(), 0, 256);
                // table[0] -> heap slot 0 (UAV), table[1] -> heap slot 2 (24-byte raw SRV)
                lp.cast::<u32>().write(0);
                lp.cast::<u32>().add(1).write(2);
                lists.Unmap(0, None);

                let heap: ID3D12DescriptorHeap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: 8,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .map_err(|e| e.to_string())?;
                let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
                let cpu = heap.GetCPUDescriptorHandleForHeapStart();
                let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 0,
                            NumElements: 64,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                device.CreateUnorderedAccessView(&target, None, Some(&uav), cpu);
                let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: 0,
                            NumElements: src_words.len() as u32,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                device.CreateShaderResourceView(&src, Some(&srv), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + 2 * step });

                list.SetDescriptorHeaps(&[Some(heap.clone())]);
                list.SetComputeRootSignature(&root);
                list.SetPipelineState(&pso);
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
                for (k, &(slot, kind)) in views.iter().enumerate() {
                    let param = 1 + k as u32;
                    match kind {
                        0 => list.SetComputeRootConstantBufferView(param, zero_va),
                        1 if slot == super::super::SLOT_TABLES => {
                            list.SetComputeRootShaderResourceView(param, lists.GetGPUVirtualAddress())
                        }
                        1 => list.SetComputeRootShaderResourceView(param, zero_va),
                        _ => unreachable!(),
                    }
                }
                let dwords = shader.user_data_dwords().max(1) as usize;
                let mut ud = vec![0u32; dwords];
                for u in &shader.user_data {
                    ud[u.index as usize] = match (u.root, u.slot) {
                        (RootType::Constants, 0) if u.dword == 0 => byte_offset,
                        _ => 0,
                    };
                }
                list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                list.Dispatch(1, 1, 1);
                list.ResourceBarrier(&[transition(
                    &target,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyBufferRegion(&back, 0, &target, 0, (4 * out_dwords) as u64);
                list.Close().map_err(|e| e.to_string())?;
                queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| e.to_string())?)]);
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
                queue.Signal(&fence, 1).map_err(|e| e.to_string())?;
                while fence.GetCompletedValue() < 1 {
                    if let Err(e) = device.GetDeviceRemovedReason() {
                        return Err(format!("device removed: {e}"));
                    }
                    std::thread::yield_now();
                }
                let mut rp = std::ptr::null_mut();
                back.Map(0, None, Some(&mut rp)).map_err(|e| e.to_string())?;
                let out = std::slice::from_raw_parts(rp.cast::<u32>(), out_dwords).to_vec();
                back.Unmap(0, None);
                Ok(out)
            }
        };

        let mut ran = 0usize;
        for (backend, warp) in [("hardware", false), ("WARP", true)] {
            let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
            let Ok(host) = device(warp) else { continue };
            ran += 1;
            assert_eq!(
                run_case(&host, &shader_x4, 8, 4).expect(backend),
                vec![0x99AA_BBCC, 0xDDEE_FF00, 0x1357_9BDF, 0x2468_ACE0],
                "{backend}: aligned x4"
            );
            assert_eq!(
                run_case(&host, &shader_x4, 16, 4).expect(backend),
                vec![0x1357_9BDF, 0x2468_ACE0, 0, 0],
                "{backend}: partial OOB x4 must zero trailing components"
            );
            assert_eq!(
                run_case(&host, &shader_x4, 64, 4).expect(backend),
                vec![0, 0, 0, 0],
                "{backend}: full OOB x4"
            );
            assert_eq!(
                run_case(&host, &shader_x8, 0, 8).expect(backend),
                vec![0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00, 0x1357_9BDF, 0x2468_ACE0, 0, 0],
                "{backend}: x8 spanning buffer end"
            );
        }
        assert!(ran > 0, "expected at least one D3D12 backend (hardware or WARP)");
    }
}
