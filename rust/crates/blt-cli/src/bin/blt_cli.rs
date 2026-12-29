//! `blt-cli` binary entry point (identical CLI to `blt-rust-ts`).

#![forbid(unsafe_code)]

use std::process::ExitCode;

fn main() -> ExitCode {
    blt_cli::main_entry()
}
