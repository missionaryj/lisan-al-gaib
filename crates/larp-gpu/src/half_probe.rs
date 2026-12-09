//! Check the active device's half-float conversions before the shader cache opens.
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Error, Interface, Result};

use crate::host::{root_param_descriptor, root_signature_from_params, transition};

/// Resources exist only during the probe and the caller's queue starts idle.
pub(crate) fn matches(device: &ID3D12Device, queue: &ID3D12CommandQueue) -> Result<bool> {
    let mut support = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
    // SAFETY: `support` is valid for the duration of the call.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS4,
            (&raw mut support).cast(),
            size_of_val(&support) as u32,
        )?;
    }
    if !support.Native16BitShaderOpsSupported.as_bool() {
        return Ok(false);
    }
    let (shader, expected) = larp_shader::emit::half_convert::probe();
    run_probe(device, queue, &shader, &expected, "half-float conversion")
}

/// Check whether DXIL `FMax`/`FMin` preserve signed-zero ordering (`-0 < +0`) on this device.
pub(crate) fn min_max_matches(device: &ID3D12Device, queue: &ID3D12CommandQueue) -> Result<bool> {
    let (shader, expected) = larp_shader::emit::half_convert::min_max_probe();
    run_probe(device, queue, &shader, &expected, "signed-zero min/max")
}

fn run_probe(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    shader: &[u8],
    expected: &[[u32; 2]],
    label: &str,
) -> Result<bool> {
    // SAFETY: all descriptors refer to data held through the call. The GPU
    // resources, list, allocator and PSO stay alive until the fence completes.
    unsafe {
        let size = size_of_val(expected) as u64;
        let mut uav = root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0);
        uav.Anonymous.Descriptor.RegisterSpace = larp_shader::emit::ROOT_CBV_SPACE;
        let root = root_signature_from_params(device, &[uav])?;
        let pso: ID3D12PipelineState =
            device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: shader.as_ptr().cast(),
                    BytecodeLength: shader.len(),
                },
                ..Default::default()
            })?;
        let make_buffer = |kind, state, flags| -> Result<ID3D12Resource> {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                CreationNodeMask: 1,
                VisibleNodeMask: 1,
                ..Default::default()
            };
            let mut desc = crate::poolheap::buffer_desc(size);
            desc.Flags = flags;
            let mut buffer = None;
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut buffer,
            )?;
            buffer.ok_or_else(Error::empty)
        };
        let output = make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        )?;
        let readback = make_buffer(
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE,
        )?;
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, &pso)?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        list.SetComputeRootSignature(&root);
        list.SetComputeRootUnorderedAccessView(0, output.GetGPUVirtualAddress());
        list.Dispatch(expected.len() as u32, 1, 1);
        list.ResourceBarrier(&[transition(
            &output,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyBufferRegion(&readback, 0, &output, 0, size);
        list.Close()?;
        queue.ExecuteCommandLists(&[Some(list.cast()?)]);
        queue.Signal(&fence, 1)?;
        // A null event waits synchronously. If the driver cannot register
        // the wait, retain the submitted resources until completion/removal.
        if fence.SetEventOnCompletion(1, HANDLE::default()).is_err() {
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
        }
        device.GetDeviceRemovedReason()?;
        let mut mapped = std::ptr::null_mut();
        let range = D3D12_RANGE {
            Begin: 0,
            End: size as usize,
        };
        readback.Map(0, Some(&range), Some(&mut mapped))?;
        let actual = std::slice::from_raw_parts(mapped.cast::<[u32; 2]>(), expected.len());
        let matched = actual == expected;
        if !matched {
            let mismatches: Vec<String> = actual
                .iter()
                .zip(expected.iter())
                .enumerate()
                .filter(|(_, (a, e))| a != e)
                .take(8)
                .map(|(i, (a, e))| format!("#{i}: got=[{:#x},{:#x}] expected=[{:#x},{:#x}]", a[0], a[1], e[0], e[1]))
                .collect();
            tracing::info!(
                probe = label,
                total = expected.len(),
                first_mismatches = mismatches.join("; "),
                "host shader probe mismatch"
            );
        }
        readback.Unmap(0, Some(&D3D12_RANGE::default()));
        Ok(matched)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;

    #[test]
    #[ignore = "requires an RDNA2 device with native 16-bit shader operations"]
    fn native_half_rounds_intermediate_results_on_rdna2() {
        // SAFETY: the queue belongs to the device and both outlive the dispatch.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
            let device = device.unwrap();
            let queue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            assert!(matches(&device, &queue).unwrap());
        }
    }

    #[test]
    #[ignore = "requires a D3D12 GPU to probe signed-zero FMin/FMax behavior"]
    fn native_min_max_preserves_signed_zero() {
        // SAFETY: the queue belongs to the device and both outlive the dispatch.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
            let device = device.unwrap();
            let queue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            assert!(min_max_matches(&device, &queue).unwrap());
        }
    }
}
