//! `blt-rust-ts` binary entry point.

#![forbid(unsafe_code)]

use std::process::ExitCode;

fn main() -> ExitCode {
    blt_cli::main_entry()
}
