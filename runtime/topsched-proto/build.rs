//! Generates the protobuf code of `topsched-proto`. See
//! `build_support/codegen.rs` for the pipeline.
//!
//! * Every `.proto` file under `proto/topsched/v1/` is compiled with
//!   protox, with `proto/` as the include root: `protoc` is not needed.
//! * The `FileDescriptorSet` is written to `OUT_DIR/topsched_v1_descriptor.bin`.
//! * prost messages and tonic clients and servers are generated for
//!   `topsched.v1`, and for the self-test package under `fixtures/`,
//!   which only the crate's own unit tests compile.

#[path = "build_support/codegen.rs"]
mod codegen;

use std::path::{Path, PathBuf};

fn rerun_on(dir: &Path, files: &[PathBuf]) {
    println!("cargo:rerun-if-changed={}", dir.display());
    for file in files {
        println!("cargo:rerun-if-changed={}", file.display());
    }
}

fn run() -> Result<(), codegen::CodegenError> {
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("set by cargo"));
    let transport = std::env::var_os("CARGO_FEATURE_TRANSPORT").is_some();
    println!("cargo:rerun-if-changed=build_support/codegen.rs");

    // The API.
    let proto_root = manifest.join("proto");
    let api = proto_root.join("topsched").join("v1");
    let files = codegen::proto_files(&api)?;
    rerun_on(&api, &files);
    let fds = codegen::compile(&proto_root, &files)?;
    codegen::generate(fds, &out_dir, Some(codegen::DESCRIPTOR_FILE), transport)?;

    // The self-test package: a service, oneofs and types that cannot
    // derive `Eq`, which the API does not have yet and the pipeline must
    // handle all the same.
    let fixtures = manifest.join("fixtures").join("selftest");
    let files = codegen::proto_files(&fixtures)?;
    rerun_on(&fixtures, &files);
    let fds = codegen::compile(&fixtures, &files)?;
    codegen::generate(fds, &out_dir, None, transport)?;
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
