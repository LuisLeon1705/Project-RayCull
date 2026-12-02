//! Capa CUDA de RayCull.
//!
//! - Los kernels (`kernels/*.cu`) se compilan a cubin con `nvcc` en `build.rs` y se incrustan aquí.
//! - `cudarc` se usa solo para cargar el driver (carga dinámica), crear el contexto y cargar módulos.
//! - El camino crítico (memcpy, eventos, lanzamientos) usa la API cruda del driver (`sys::cu*`) para
//!   no medir la sobrecarga de la envoltura segura.
pub use cudarc;
use cudarc::driver::{sys, CudaContext, CudaFunction, CudaModule};
use cudarc::nvrtc::Ptx;
use std::ffi::c_void;
use std::sync::Arc;

pub const MISC_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/misc.cubin"));
pub const PING_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ping.cubin"));
pub const ATTN_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/attn.cubin"));
pub const TOKIDX_BENCH_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tokidx_bench.cubin"));
pub const TOKIDX_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tokidx.cubin"));
pub const TOKIDX_CUBIN_I32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tokidx_i32.cubin"));
pub const MODEL_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/model.cubin"));
/// Variantes para head_dim 128:
/// - Qwen2.5-7B: 28 cabezas Q, 4 KV (G=7)
/// - Qwen2.5-14B: 40 cabezas Q, 8 KV (G=5)
/// - Llama-3.1-8B: 32 cabezas Q, 8 KV (G=4)
pub const MODEL_CUBIN_D128: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/model_d128.cubin"));
pub const TOKIDX_CUBIN_D128: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tokidx_d128.cubin"));
pub const TOKIDX_CUBIN_D128_I32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tokidx_d128_i32.cubin"));

pub const MODEL_CUBIN_D128_Q40_K8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/model_d128_q40_k8.cubin"));
pub const TOKIDX_CUBIN_D128_Q40_K8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tokidx_d128_q40_k8.cubin"));
pub const TOKIDX_CUBIN_D128_Q40_K8_I32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tokidx_d128_q40_k8_i32.cubin"));

pub const MODEL_CUBIN_D128_Q32_K8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/model_d128_q32_k8.cubin"));
pub const TOKIDX_CUBIN_D128_Q32_K8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tokidx_d128_q32_k8.cubin"));
pub const TOKIDX_CUBIN_D128_Q32_K8_I32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tokidx_d128_q32_k8_i32.cubin"));

/// Cubin del índice para una geometría y una dimensión del índice (16 o 32).
pub fn tokidx_cubin(head_dim: usize, nq: usize, nkv: usize, didx: usize) -> Result<&'static [u8]> {
    match (head_dim, nq, nkv, didx) {
        (64, 14, 2, 16) => Ok(TOKIDX_CUBIN),
        (64, 14, 2, 32) => Ok(TOKIDX_CUBIN_I32),
        (128, 28, 4, 16) => Ok(TOKIDX_CUBIN_D128),
        (128, 28, 4, 32) => Ok(TOKIDX_CUBIN_D128_I32),
        (128, 40, 8, 16) => Ok(TOKIDX_CUBIN_D128_Q40_K8),
        (128, 40, 8, 32) => Ok(TOKIDX_CUBIN_D128_Q40_K8_I32),
        (128, 32, 8, 16) => Ok(TOKIDX_CUBIN_D128_Q32_K8),
        (128, 32, 8, 32) => Ok(TOKIDX_CUBIN_D128_Q32_K8_I32),
        g => Err(format!("índice sin kernels compilados (head_dim, Q, KV, d) = {g:?}; añádelo en build.rs").into()),
    }
}

/// Cubins del modelo y del índice para una geometría (head_dim, cabezas Q, cabezas KV).
pub fn engine_cubins(head_dim: usize, nq: usize, nkv: usize) -> Result<(&'static [u8], &'static [u8])> {
    match (head_dim, nq, nkv) {
        (64, 14, 2) => Ok((MODEL_CUBIN, TOKIDX_CUBIN)),
        (128, 28, 4) => Ok((MODEL_CUBIN_D128, TOKIDX_CUBIN_D128)),
        (128, 40, 8) => Ok((MODEL_CUBIN_D128_Q40_K8, TOKIDX_CUBIN_D128_Q40_K8)),
        (128, 32, 8) => Ok((MODEL_CUBIN_D128_Q32_K8, TOKIDX_CUBIN_D128_Q32_K8)),
        g => Err(format!("geometría sin kernels compilados (head_dim, Q, KV) = {g:?}; añádela en build.rs").into()),
    }
}

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T> = std::result::Result<T, Error>;

pub const HOST_PORTABLE: u32 = sys::CU_MEMHOSTALLOC_PORTABLE;
pub const HOST_MAPPED: u32 = sys::CU_MEMHOSTALLOC_DEVICEMAP;
pub const HOST_WC: u32 = sys::CU_MEMHOSTALLOC_WRITECOMBINED;

#[inline]
pub fn check(r: sys::CUresult, what: &str) -> Result<()> {
    if r == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!("{what} falló: {r:?}").into())
    }
}

/// Contexto primario del dispositivo, ligado al hilo que lo crea.
pub struct Gpu {
    pub ctx: Arc<CudaContext>,
}

impl Gpu {
    pub fn new(ordinal: usize) -> Result<Self> {
        let ctx = CudaContext::new(ordinal)?;
        ctx.bind_to_thread()?;
        Ok(Self { ctx })
    }
    pub fn name(&self) -> Result<String> {
        Ok(self.ctx.name()?)
    }
    /// (libre, total) en bytes.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        Ok(self.ctx.mem_get_info()?)
    }
    pub fn attr(&self, a: sys::CUdevice_attribute) -> Result<i32> {
        Ok(self.ctx.attribute(a)?)
    }
    pub fn sm_count(&self) -> Result<i32> {
        self.attr(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    }
    pub fn module(&self, cubin: &[u8]) -> Result<Module> {
        Ok(Module(self.ctx.load_module(Ptx::from_binary(cubin.to_vec()))?))
    }
    pub fn alloc(&self, bytes: usize) -> Result<DevBuf> {
        let mut ptr: sys::CUdeviceptr = 0;
        unsafe { check(sys::cuMemAlloc_v2(&mut ptr, bytes.max(1)), "cuMemAlloc")? };
        Ok(DevBuf { ptr, bytes, _ctx: self.ctx.clone() })
    }
    /// Memoria host bloqueada (pinned). Con `HOST_MAPPED` además obtiene su puntero de dispositivo.
    pub fn alloc_host(&self, bytes: usize, flags: u32) -> Result<HostBuf> {
        let mut p: *mut c_void = std::ptr::null_mut();
        unsafe { check(sys::cuMemHostAlloc(&mut p, bytes.max(1), flags), "cuMemHostAlloc")? };
        let mut dptr: sys::CUdeviceptr = 0;
        if flags & HOST_MAPPED != 0 {
            unsafe { check(sys::cuMemHostGetDevicePointer_v2(&mut dptr, p, 0), "cuMemHostGetDevicePointer")? };
        }
        Ok(HostBuf { ptr: p as *mut u8, bytes, dptr, _ctx: self.ctx.clone() })
    }
}

pub struct Module(Arc<CudaModule>);
impl Module {
    pub fn func(&self, name: &str) -> Result<Func> {
        Ok(Func(self.0.load_function(name)?))
    }
}

pub struct Func(CudaFunction);
impl Func {
    pub fn raw(&self) -> sys::CUfunction {
        self.0.cu_function()
    }
}

pub struct DevBuf {
    pub ptr: sys::CUdeviceptr,
    pub bytes: usize,
    _ctx: Arc<CudaContext>,
}
impl DevBuf {
    /// Puntero desplazado `off` bytes.
    pub fn at(&self, off: usize) -> sys::CUdeviceptr {
        debug_assert!(off <= self.bytes);
        self.ptr + off as u64
    }
}
impl Drop for DevBuf {
    fn drop(&mut self) {
        unsafe {
            sys::cuMemFree_v2(self.ptr);
        }
    }
}

pub struct HostBuf {
    pub ptr: *mut u8,
    pub bytes: usize,
    /// Puntero de dispositivo (solo si se pidió `HOST_MAPPED`; si no, 0).
    pub dptr: sys::CUdeviceptr,
    _ctx: Arc<CudaContext>,
}
impl HostBuf {
    pub fn as_slice<T: Copy>(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, self.bytes / std::mem::size_of::<T>()) }
    }
    pub fn as_mut_slice<T: Copy>(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.bytes / std::mem::size_of::<T>()) }
    }
}
impl Drop for HostBuf {
    fn drop(&mut self) {
        unsafe {
            sys::cuMemFreeHost(self.ptr as *mut c_void);
        }
    }
}

pub struct Stream(pub sys::CUstream);
impl Stream {
    pub fn new() -> Result<Self> {
        let mut s: sys::CUstream = std::ptr::null_mut();
        unsafe {
            check(
                sys::cuStreamCreate(&mut s, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32),
                "cuStreamCreate",
            )?
        };
        Ok(Self(s))
    }
    pub fn sync(&self) -> Result<()> {
        unsafe { check(sys::cuStreamSynchronize(self.0), "cuStreamSynchronize") }
    }
    /// `true` si todo lo encolado terminó. En WDDM también fuerza el envío del lote de comandos.
    pub fn query(&self) -> Result<bool> {
        let r = unsafe { sys::cuStreamQuery(self.0) };
        match r {
            sys::CUresult::CUDA_SUCCESS => Ok(true),
            sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            e => Err(format!("cuStreamQuery: {e:?}").into()),
        }
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        unsafe {
            sys::cuStreamDestroy_v2(self.0);
        }
    }
}

pub struct Event(pub sys::CUevent);
impl Event {
    pub fn new(timing: bool) -> Result<Self> {
        let mut e: sys::CUevent = std::ptr::null_mut();
        let flags = if timing { 0 } else { sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32 };
        unsafe { check(sys::cuEventCreate(&mut e, flags), "cuEventCreate")? };
        Ok(Self(e))
    }
    pub fn record(&self, s: &Stream) -> Result<()> {
        unsafe { check(sys::cuEventRecord(self.0, s.0), "cuEventRecord") }
    }
    pub fn sync(&self) -> Result<()> {
        unsafe { check(sys::cuEventSynchronize(self.0), "cuEventSynchronize") }
    }
    pub fn query(&self) -> Result<bool> {
        let r = unsafe { sys::cuEventQuery(self.0) };
        match r {
            sys::CUresult::CUDA_SUCCESS => Ok(true),
            sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            e => Err(format!("cuEventQuery: {e:?}").into()),
        }
    }
    /// Milisegundos entre `start` y `self` (ambos con timing).
    pub fn since_ms(&self, start: &Event) -> Result<f32> {
        let mut ms = 0f32;
        unsafe { check(sys::cuEventElapsedTime_v2(&mut ms, start.0, self.0), "cuEventElapsedTime")? };
        Ok(ms)
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        unsafe {
            sys::cuEventDestroy_v2(self.0);
        }
    }
}

/// # Safety
/// `src` debe apuntar a `bytes` válidos (pinned para que sea realmente asíncrono).
pub unsafe fn htod_async(dst: sys::CUdeviceptr, src: *const u8, bytes: usize, s: &Stream) -> Result<()> {
    check(sys::cuMemcpyHtoDAsync_v2(dst, src as *const c_void, bytes, s.0), "cuMemcpyHtoDAsync")
}
/// # Safety
/// `dst` debe apuntar a `bytes` escribibles (pinned para que sea realmente asíncrono).
pub unsafe fn dtoh_async(dst: *mut u8, src: sys::CUdeviceptr, bytes: usize, s: &Stream) -> Result<()> {
    check(sys::cuMemcpyDtoHAsync_v2(dst as *mut c_void, src, bytes, s.0), "cuMemcpyDtoHAsync")
}
pub fn memset_async(dst: sys::CUdeviceptr, val: u8, bytes: usize, s: &Stream) -> Result<()> {
    unsafe { check(sys::cuMemsetD8Async(dst, val, bytes, s.0), "cuMemsetD8Async") }
}
/// Copia síncrona H2D. Desde memoria paginable `cuMemcpyHtoD` puede volver antes de que acabe el
/// DMA, y nuestros streams son NON_BLOCKING (no se ordenan con el stream por defecto): sin el
/// `cuCtxSynchronize` un kernel posterior podría leer datos viejos.
pub fn htod<T: Copy>(dst: sys::CUdeviceptr, src: &[T]) -> Result<()> {
    unsafe {
        check(
            sys::cuMemcpyHtoD_v2(dst, src.as_ptr() as *const c_void, std::mem::size_of_val(src)),
            "cuMemcpyHtoD",
        )?;
        check(sys::cuCtxSynchronize(), "cuCtxSynchronize")
    }
}
pub fn dtoh<T: Copy>(dst: &mut [T], src: sys::CUdeviceptr) -> Result<()> {
    unsafe {
        check(
            sys::cuMemcpyDtoH_v2(dst.as_mut_ptr() as *mut c_void, src, std::mem::size_of_val(dst)),
            "cuMemcpyDtoH",
        )
    }
}

/// Lanza un kernel con la API cruda.
///
/// # Safety
/// `args` debe coincidir en número, orden y tipo con la firma del kernel.
pub unsafe fn launch(
    f: &Func,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    smem: u32,
    s: &Stream,
    args: &mut [*mut c_void],
) -> Result<()> {
    check(
        sys::cuLaunchKernel(
            f.raw(),
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            smem,
            s.0,
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        ),
        "cuLaunchKernel",
    )
}

/// Construye el array de punteros a argumentos para `launch`. Los argumentos deben ser expresiones
/// con el tipo exacto del parámetro del kernel (u64 para punteros, i32, u32, f32, i64...).
#[macro_export]
macro_rules! kargs {
    ($($a:expr),* $(,)?) => {
        &mut [$( (&$a) as *const _ as *mut ::std::ffi::c_void ),*]
    };
}

// ------------------------------------------------------------------ cuBLAS
use cudarc::cublas::sys as blas;

/// Handle de cuBLAS ligado a un stream. GEMM con pesos bf16 y acumulación fp32.
pub struct Blas(blas::cublasHandle_t);

impl Blas {
    pub fn new(s: &Stream) -> Result<Self> {
        let mut h: blas::cublasHandle_t = std::ptr::null_mut();
        unsafe {
            let r = blas::cublasCreate_v2(&mut h);
            if r != blas::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                return Err(format!("cublasCreate: {r:?}").into());
            }
            let r = blas::cublasSetStream_v2(h, s.0 as blas::cudaStream_t);
            if r != blas::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                return Err(format!("cublasSetStream: {r:?}").into());
            }
        }
        Ok(Self(h))
    }

    /// Y[rows, n] (fp32, fila mayor) = beta·Y + X[rows, k] (bf16) · W[n, k]^T (bf16, fila mayor, como en
    /// los checkpoints de HF). Con beta = 1 acumula sobre Y (suma residual gratis).
    pub fn gemm_bf16(&self, x: u64, w: u64, y: u64, rows: usize, n: usize, k: usize, beta: f32) -> Result<()> {
        self.gemm_bf16_ld(x, w, y, rows, n, k, n, beta)
    }

    /// Como `gemm_bf16`, con `ldy` floats entre filas de y (para escribir una franja de columnas de una salida más ancha).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_ld(&self, x: u64, w: u64, y: u64, rows: usize, n: usize, k: usize, ldy: usize, beta: f32) -> Result<()> {
        let alpha = 1.0f32;
        let r = unsafe {
            blas::cublasGemmEx(
                self.0,
                blas::cublasOperation_t::CUBLAS_OP_T,
                blas::cublasOperation_t::CUBLAS_OP_N,
                n as i32,
                rows as i32,
                k as i32,
                &alpha as *const f32 as *const c_void,
                w as *const c_void,
                blas::cudaDataType::CUDA_R_16BF,
                k as i32,
                x as *const c_void,
                blas::cudaDataType::CUDA_R_16BF,
                k as i32,
                &beta as *const f32 as *const c_void,
                y as *mut c_void,
                blas::cudaDataType::CUDA_R_32F,
                ldy as i32,
                blas::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                blas::cublasGemmAlgo_t::CUBLAS_GEMM_DFALT,
            )
        };
        if r != blas::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return Err(format!("cublasGemmEx: {r:?}").into());
        }
        Ok(())
    }
}

impl Drop for Blas {
    fn drop(&mut self) {
        unsafe {
            blas::cublasDestroy_v2(self.0);
        }
    }
}

impl Blas {
    /// Fija un espacio de trabajo propio (necesario para capturar las GEMM en un CUDA Graph sin que
    /// cuBLAS reserve memoria durante la captura).
    pub fn set_workspace(&self, ws: &DevBuf) -> Result<()> {
        let r = unsafe { blas::cublasSetWorkspace_v2(self.0, ws.ptr as *mut c_void, ws.bytes) };
        if r != blas::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return Err(format!("cublasSetWorkspace: {r:?}").into());
        }
        Ok(())
    }
}

// ------------------------------------------------------------------ CUDA Graphs
impl Stream {
    /// Empieza a capturar en un grafo todo lo que se encole en este stream (modo local al hilo).
    pub fn begin_capture(&self) -> Result<()> {
        unsafe {
            check(
                sys::cuStreamBeginCapture_v2(self.0, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
                "cuStreamBeginCapture",
            )
        }
    }
    /// Termina la captura e instancia el grafo.
    pub fn end_capture(&self) -> Result<Graph> {
        let mut g: sys::CUgraph = std::ptr::null_mut();
        unsafe {
            check(sys::cuStreamEndCapture(self.0, &mut g), "cuStreamEndCapture")?;
            let mut e: sys::CUgraphExec = std::ptr::null_mut();
            let r = sys::cuGraphInstantiateWithFlags(&mut e, g, 0);
            if r != sys::CUresult::CUDA_SUCCESS {
                sys::cuGraphDestroy(g);
                return Err(format!("cuGraphInstantiate falló: {r:?}").into());
            }
            Ok(Graph { g, e })
        }
    }
    /// El stream espera a `ev` (en captura crea una arista entre ramas del grafo).
    pub fn wait(&self, ev: &Event) -> Result<()> {
        unsafe { check(sys::cuStreamWaitEvent(self.0, ev.0, 0), "cuStreamWaitEvent") }
    }
}

/// Grafo instanciado: un lanzamiento reproduce toda la secuencia capturada.
pub struct Graph {
    g: sys::CUgraph,
    e: sys::CUgraphExec,
}
unsafe impl Send for Graph {}
impl Graph {
    pub fn launch(&self, s: &Stream) -> Result<()> {
        unsafe { check(sys::cuGraphLaunch(self.e, s.0), "cuGraphLaunch") }
    }
}
impl Drop for Graph {
    fn drop(&mut self) {
        unsafe {
            sys::cuGraphExecDestroy(self.e);
            sys::cuGraphDestroy(self.g);
        }
    }
}

/// Copia 2D asíncrona host → dispositivo (`height` filas de `width` bytes; pitches en bytes).
///
/// # Safety
/// `src` debe ser memoria host bloqueada válida para `height` filas de `spitch` bytes.
pub unsafe fn memcpy2d_htod_async(dst: sys::CUdeviceptr, dpitch: usize, src: *const u8, spitch: usize, width: usize, height: usize,
                                  s: &Stream) -> Result<()> {
    let p = sys::CUDA_MEMCPY2D {
        srcXInBytes: 0,
        srcY: 0,
        srcMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_HOST,
        srcHost: src as *const c_void,
        srcDevice: 0,
        srcArray: std::ptr::null_mut(),
        srcPitch: spitch,
        dstXInBytes: 0,
        dstY: 0,
        dstMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
        dstHost: std::ptr::null_mut(),
        dstDevice: dst,
        dstArray: std::ptr::null_mut(),
        dstPitch: dpitch,
        WidthInBytes: width,
        Height: height,
    };
    check(sys::cuMemcpy2DAsync_v2(&p, s.0), "cuMemcpy2DAsync")
}

/// Copia 2D asíncrona dispositivo → host (`height` filas de `width` bytes; pitches en bytes).
///
/// # Safety
/// `dst` debe ser memoria host bloqueada válida para `height` filas de `dpitch` bytes.
pub unsafe fn memcpy2d_dtoh_async(dst: *mut u8, dpitch: usize, src: sys::CUdeviceptr, spitch: usize, width: usize, height: usize,
                                  s: &Stream) -> Result<()> {
    let p = sys::CUDA_MEMCPY2D {
        srcXInBytes: 0,
        srcY: 0,
        srcMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
        srcHost: std::ptr::null(),
        srcDevice: src,
        srcArray: std::ptr::null_mut(),
        srcPitch: spitch,
        dstXInBytes: 0,
        dstY: 0,
        dstMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_HOST,
        dstHost: dst as *mut c_void,
        dstDevice: 0,
        dstArray: std::ptr::null_mut(),
        dstPitch: dpitch,
        WidthInBytes: width,
        Height: height,
    };
    check(sys::cuMemcpy2DAsync_v2(&p, s.0), "cuMemcpy2DAsync")
}

/// Copia asíncrona dispositivo → dispositivo.
pub fn dtod_async(dst: sys::CUdeviceptr, src: sys::CUdeviceptr, bytes: usize, s: &Stream) -> Result<()> {
    unsafe { check(sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, s.0), "cuMemcpyDtoDAsync") }
}
