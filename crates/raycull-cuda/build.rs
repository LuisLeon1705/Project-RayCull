//! Compila `kernels/*.cu` a cubin (sm_86 por defecto) con nvcc y los deja en OUT_DIR.
//! En Windows localiza cl.exe con el crate `cc` y se lo pasa a nvcc vía `-ccbin`.
use std::{env, path::PathBuf, process::Command};

const KERNELS: &[&str] = &["misc", "ping", "attn", "tokidx", "model"];

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cuda = env::var("CUDA_PATH")
        .or_else(|_| env::var("CUDA_HOME"))
        .expect("CUDA_PATH/CUDA_HOME no definido: instala el CUDA Toolkit");
    let nvcc = PathBuf::from(&cuda)
        .join("bin")
        .join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" });
    let arch = env::var("RAYCULL_CUDA_ARCH").unwrap_or_else(|_| "sm_86".into());
    println!("cargo:rerun-if-env-changed=RAYCULL_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-changed=kernels/common.cuh");
    println!("cargo:rerun-if-changed=kernels/step.cuh");

    let target = env::var("TARGET").unwrap();
    let cl = if target.contains("msvc") {
        cc::windows_registry::find_tool(&target, "cl.exe")
    } else {
        None
    };

    for k in KERNELS {
        let src = PathBuf::from("kernels").join(format!("{k}.cu"));
        println!("cargo:rerun-if-changed={}", src.display());
        let dst = out.join(format!("{k}.cubin"));
        let mut cmd = Command::new(&nvcc);
        cmd.arg("-cubin")
            .arg(format!("-arch={arch}"))
            .args(["-O3", "-lineinfo", "--use_fast_math", "-std=c++17", "-Ikernels"])
            .arg("-o")
            .arg(&dst)
            .arg(&src);
        if let Some(cl) = &cl {
            cmd.arg("-ccbin").arg(cl.path().parent().unwrap());
            for (key, val) in cl.get_envs() {
                cmd.env(key, val);
            }
        }
        let o = cmd.output().expect("no se pudo ejecutar nvcc");
        if !o.status.success() {
            panic!(
                "nvcc falló en {k}.cu:\n{}\n{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
        }
    }
}
