//! Compila `kernels/*.cu` a cubin (sm_86 por defecto) con nvcc y los deja en OUT_DIR.
//! En Windows localiza cl.exe con el crate `cc` y se lo pasa a nvcc vía `-ccbin`.
use std::{env, path::PathBuf, process::Command};

const KERNELS: &[&str] = &["misc", "ping", "attn", "tokidx_bench", "tokidx", "model"];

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
    println!("cargo:rerun-if-changed=kernels/tokidx_common.cuh");

    let target = env::var("TARGET").unwrap();
    let cl = if target.contains("msvc") {
        cc::windows_registry::find_tool(&target, "cl.exe")
    } else {
        None
    };

    // (núcleo, nombre, definiciones): model y tokidx se compilan para cada geometría de cabeza;
    // tokidx_bench se compila una sola vez para raycull-bench.
    let mut jobs: Vec<(&str, String, Vec<&str>)> = KERNELS.iter().map(|k| (*k, k.to_string(), vec![])).collect();
    // índice d=32 para D=64 (0.5B)
    jobs.push(("tokidx", "tokidx_i32".into(), vec!["-DDIDX=32"]));
    for k in ["model", "tokidx"] {
        jobs.push((k, format!("{k}_d128"), vec!["-DHD=128", "-DNQ=28", "-DNKV=4"]));
    }
    // índice d=32 para D=128 (7B)
    jobs.push(("tokidx", "tokidx_d128_i32".into(), vec!["-DHD=128", "-DNQ=28", "-DNKV=4", "-DDIDX=32"]));
    for (k, name, defs) in jobs {
        let src = PathBuf::from("kernels").join(format!("{k}.cu"));
        println!("cargo:rerun-if-changed={}", src.display());
        let dst = out.join(format!("{name}.cubin"));
        let mut cmd = Command::new(&nvcc);
        cmd.arg("-cubin")
            .arg(format!("-arch={arch}"))
            .args(["-O3", "-lineinfo", "--use_fast_math", "-std=c++17", "-Ikernels"])
            .args(&defs)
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
                "nvcc falló en {name}:\n{}\n{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
        }
    }
}
