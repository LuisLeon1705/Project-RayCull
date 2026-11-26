//! Afinidad de hilos y memoria grande (páginas normales o páginas grandes de 2 MB) en Windows.
use std::ffi::c_void;
use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_NOT_ALL_ASSIGNED, HANDLE, LUID};
use windows_sys::Win32::Security::{
    AdjustTokenPrivileges, LookupPrivilegeValueW, LUID_AND_ATTRIBUTES, SE_PRIVILEGE_ENABLED, TOKEN_ADJUST_PRIVILEGES,
    TOKEN_PRIVILEGES, TOKEN_QUERY,
};
use windows_sys::Win32::System::Memory::{
    GetLargePageMinimum, VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_LARGE_PAGES, MEM_RELEASE, MEM_RESERVE,
    PAGE_READWRITE,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThread, OpenProcessToken, SetThreadAffinityMask};

/// Fija el hilo actual a un procesador lógico. En Windows los hermanos SMT son contiguos:
/// núcleo físico c -> lógicos 2c y 2c+1.
pub fn pin_current_thread(cpu: usize) {
    unsafe {
        SetThreadAffinityMask(GetCurrentThread(), 1usize << cpu);
    }
}

/// Procesadores lógicos para `n` hilos: uno por núcleo físico (0,2,4,...) hasta 8; luego todos.
pub fn cpus_for(n: usize) -> Vec<usize> {
    if n <= 8 {
        (0..n).map(|c| 2 * c).collect()
    } else {
        (0..n.min(16)).collect()
    }
}

/// Intenta habilitar SeLockMemoryPrivilege (necesario para MEM_LARGE_PAGES).
fn enable_lock_memory_privilege() -> Result<(), String> {
    unsafe {
        let mut token: HANDLE = std::ptr::null_mut();
        if OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &mut token) == 0 {
            return Err(format!("OpenProcessToken: error {}", GetLastError()));
        }
        let name: Vec<u16> = "SeLockMemoryPrivilege\0".encode_utf16().collect();
        let mut luid = LUID { LowPart: 0, HighPart: 0 };
        if LookupPrivilegeValueW(std::ptr::null(), name.as_ptr(), &mut luid) == 0 {
            CloseHandle(token);
            return Err(format!("LookupPrivilegeValue: error {}", GetLastError()));
        }
        let tp = TOKEN_PRIVILEGES {
            PrivilegeCount: 1,
            Privileges: [LUID_AND_ATTRIBUTES { Luid: luid, Attributes: SE_PRIVILEGE_ENABLED }],
        };
        let ok = AdjustTokenPrivileges(token, 0, &tp, 0, std::ptr::null_mut(), std::ptr::null_mut());
        let err = GetLastError();
        CloseHandle(token);
        if ok == 0 || err == ERROR_NOT_ALL_ASSIGNED {
            return Err("la cuenta no tiene el derecho 'Bloquear páginas en memoria' (SeLockMemoryPrivilege)".into());
        }
        Ok(())
    }
}

/// Bloque grande de memoria del SO (VirtualAlloc), alineado a página.
pub struct BigBuf {
    pub ptr: *mut u8,
    pub bytes: usize,
    #[allow(dead_code)]
    pub large: bool,
}
unsafe impl Send for BigBuf {}
unsafe impl Sync for BigBuf {}

impl BigBuf {
    pub fn normal(bytes: usize) -> Result<Self, String> {
        let p = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if p.is_null() {
            return Err(format!("VirtualAlloc({bytes}) falló: error {}", unsafe { GetLastError() }));
        }
        Ok(Self { ptr: p as *mut u8, bytes, large: false })
    }

    /// Páginas grandes (2 MB). Falla con un motivo si no hay privilegio o no hay páginas contiguas.
    pub fn large(bytes: usize) -> Result<Self, String> {
        enable_lock_memory_privilege()?;
        let lp = unsafe { GetLargePageMinimum() };
        if lp == 0 {
            return Err("el sistema no soporta páginas grandes".into());
        }
        let size = bytes.div_ceil(lp) * lp;
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE)
        };
        if p.is_null() {
            return Err(format!(
                "VirtualAlloc(MEM_LARGE_PAGES, {:.1} GiB) falló: error {} (memoria física fragmentada?)",
                size as f64 / (1u64 << 30) as f64,
                unsafe { GetLastError() }
            ));
        }
        Ok(Self { ptr: p as *mut u8, bytes: size, large: true })
    }
}

impl Drop for BigBuf {
    fn drop(&mut self) {
        unsafe {
            VirtualFree(self.ptr as *mut c_void, 0, MEM_RELEASE);
        }
    }
}
