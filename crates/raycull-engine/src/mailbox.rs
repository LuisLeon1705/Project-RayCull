//! Buzón GPU↔CPU zero-copy (diseño validado en B2: ~15–18 µs p50 por ida y vuelta, sin memcpy ni eventos).
//!
//! La GPU escribe el pedido (consultas + índices de bloques del nivel en RAM) en memoria host mapeada y
//! publica `seq` en la bandera; la CPU sondea la bandera, calcula la atención parcial (o, lse) y la escribe
//! en el búfer de respuesta, que el kernel de fusión lee por PCIe.
use raycull_cuda::{Gpu, HostBuf, Result, HOST_MAPPED, HOST_PORTABLE};
use std::ptr::{read_volatile, write_volatile};
use std::time::{Duration, Instant};

pub struct Mailbox {
    pub request: HostBuf,
    pub response: HostBuf,
    pub flags: HostBuf, // [0] = seq de pedido (GPU→CPU), [16] = seq de respuesta (CPU→GPU)
}

impl Mailbox {
    pub fn new(gpu: &Gpu, request_bytes: usize, response_bytes: usize) -> Result<Self> {
        let flags_ = HOST_PORTABLE | HOST_MAPPED;
        let mut flags = gpu.alloc_host(128, flags_)?;
        flags.as_mut_slice::<u32>().fill(0);
        Ok(Self { request: gpu.alloc_host(request_bytes, flags_)?, response: gpu.alloc_host(response_bytes, flags_)?, flags })
    }

    /// Punteros de dispositivo para los kernels: (pedido, respuesta, banderas).
    pub fn device_ptrs(&self) -> (u64, u64, u64) {
        (self.request.dptr, self.response.dptr, self.flags.dptr)
    }

    /// CPU: espera a que la GPU publique el pedido `seq` (sondeo activo).
    pub fn wait_request(&self, seq: u32, timeout: Duration) -> Result<()> {
        let p = self.flags.ptr as *const u32;
        let t0 = Instant::now();
        while unsafe { read_volatile(p) } != seq {
            std::hint::spin_loop();
            if t0.elapsed() > timeout {
                return Err(format!("buzón: la GPU no publicó el pedido {seq}").into());
            }
        }
        Ok(())
    }

    /// CPU: publica la respuesta `seq` (después de escribir `response`).
    pub fn post_response(&self, seq: u32) {
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        unsafe { write_volatile((self.flags.ptr as *mut u32).add(16), seq) };
    }
}
