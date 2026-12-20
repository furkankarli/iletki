//! Development tasks for the iletki workspace: `cargo xtask <task>`.

// A command-line tool reports to the terminal.
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::fs;
use std::path::Path;
use std::process::{Command, ExitCode};

type Result<T = ()> = std::result::Result<T, String>;

/// The crates published to crates.io; they must also build for the web.
const LIBRARIES: [&str; 12] = [
    "iletki",
    "iletki-core",
    "iletki-io",
    "iletki-wgpu",
    "iletki-2d",
    "iletki-3d",
    "iletki-kit",
    "iletki-points",
    "iletki-pbr",
    "iletki-egui",
    "iletki-slint",
    "iletki-gpui",
];

/// Forbidden UI/windowing dependencies for framework-agnostic core, GPU, scene, and kit crates.
const BANNED_UI_DEPS: [&str; 12] = [
    "egui",
    "eframe",
    "egui-wgpu",
    "winit",
    "iced",
    "slint",
    "gpui",
    "gpui_platform",
    "gtk",
    "gtk4",
    "tauri",
    "fltk",
];

/// Strict workspace dependency DAG rule for each published crate in `crates/`.
struct LayerRule {
    crate_name: &'static str,
    allowed_workspace_deps: &'static [&'static str],
    forbid_external_deps: bool,
    forbid_ui_deps: bool,
}

const LAYER_RULES: [LayerRule; 12] = [
    LayerRule {
        crate_name: "iletki-core",
        allowed_workspace_deps: &[],
        forbid_external_deps: true,
        forbid_ui_deps: true,
    },
    LayerRule {
        crate_name: "iletki-io",
        allowed_workspace_deps: &["iletki-core"],
        forbid_external_deps: false,
        forbid_ui_deps: true,
    },
    LayerRule {
        crate_name: "iletki-wgpu",
        allowed_workspace_deps: &["iletki-core"],
        forbid_external_deps: false,
        forbid_ui_deps: true,
    },
    LayerRule {
        crate_name: "iletki-2d",
        allowed_workspace_deps: &["iletki-core", "iletki-wgpu"],
        forbid_external_deps: false,
        forbid_ui_deps: true,
    },
    LayerRule {
        crate_name: "iletki-3d",
        allowed_workspace_deps: &["iletki-core", "iletki-wgpu"],
        forbid_external_deps: false,
        forbid_ui_deps: true,
    },
    LayerRule {
        crate_name: "iletki-kit",
        allowed_workspace_deps: &["iletki-core", "iletki-wgpu"],
        forbid_external_deps: false,
        forbid_ui_deps: true,
    },
    LayerRule {
        crate_name: "iletki-points",
        allowed_workspace_deps: &["iletki-core", "iletki-wgpu"],
        forbid_external_deps: false,
        forbid_ui_deps: true,
    },
    LayerRule {
        crate_name: "iletki-pbr",
        allowed_workspace_deps: &["iletki-core", "iletki-wgpu"],
        forbid_external_deps: false,
        forbid_ui_deps: true,
    },
    LayerRule {
        crate_name: "iletki-egui",
        allowed_workspace_deps: &["iletki-core", "iletki-wgpu"],
        forbid_external_deps: false,
        forbid_ui_deps: false,
    },
    LayerRule {
        crate_name: "iletki-gpui",
        allowed_workspace_deps: &["iletki-core", "iletki-wgpu"],
        forbid_external_deps: false,
        forbid_ui_deps: false,
    },
    LayerRule {
        crate_name: "iletki-slint",
        allowed_workspace_deps: &["iletki-core", "iletki-wgpu"],
        forbid_external_deps: false,
        forbid_ui_deps: false,
    },
    LayerRule {
        crate_name: "iletki",
        allowed_workspace_deps: &[
            "iletki-core",
            "iletki-io",
            "iletki-wgpu",
            "iletki-2d",
            "iletki-3d",
            "iletki-kit",
            "iletki-points",
            "iletki-pbr",
        ],
        forbid_external_deps: false,
        forbid_ui_deps: true,
    },
];

const USAGE: &str = "\
usage: cargo xtask <task>

tasks:
  ci       fmt, layers, clippy, test, doc, deny and wasm, in that order
  layers   verify strict crate layer DAG and framework-agnostic boundaries
  doc      build the documentation, warnings as errors
  deny     check dependency licenses, advisories, bans and sources
  wasm     build the libraries for wasm32-unknown-unknown";

fn main() -> ExitCode {
    let result = match std::env::args().nth(1).as_deref() {
        Some("ci") => ci(),
        Some("layers") => layers(),
        Some("doc") => doc(),
        Some("deny") => deny(),
        Some("wasm") => wasm(),
        Some("-h" | "--help" | "help") | None => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Some(other) => Err(format!("unknown task `{other}`\n\n{USAGE}")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn ci() -> Result {
    step("fmt", || cargo(&["fmt", "--all", "--check"], &[]))?;
    step("layers", layers)?;
    step("clippy", || {
        cargo(
            &[
                "clippy",
                "--workspace",
                "--all-targets",
                "--all-features",
                "--locked",
                "--",
                "-D",
                "warnings",
            ],
            &[],
        )
    })?;
    step("test", || {
        // CI runs tests too slow for a software adapter in their own jobs: each name in
        // `ILETKI_CI_SKIP_TESTS` (space separated) is skipped here.
        let skip = std::env::var("ILETKI_CI_SKIP_TESTS").unwrap_or_default();
        let mut args = vec![
            "test",
            "--workspace",
            "--all-features",
            "--locked",
            "--no-fail-fast",
        ];
        let names: Vec<&str> = skip.split_whitespace().collect();
        if !names.is_empty() {
            args.push("--");
            for name in &names {
                args.extend(["--skip", name]);
            }
        }
        cargo(&args, &[])
    })?;
    step("doc", doc)?;
    step("deny", deny)?;
    step("wasm", wasm)?;
    println!("\nci: all checks passed");
    Ok(())
}

/// Verifies the strict layered crate DAG in `crates/*/Cargo.toml`:
/// - `iletki-core` has zero runtime dependencies.
/// - Layer 2 sibling crates (`iletki-2d`, `iletki-3d`, `iletki-kit`) never cross-depend.
/// - Core, GPU, scene, kit, and facade crates never depend on any UI/windowing framework.
/// - Every directory under `crates/` is explicitly accounted for in `LAYER_RULES`.
fn layers() -> Result {
    let crates_dir = Path::new("crates");
    let entries = fs::read_dir(crates_dir)
        .map_err(|e| format!("failed to read `{}`: {e}", crates_dir.display()))?;

    let mut discovered = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("failed to inspect `crates/`: {e}"))?;
        let path = entry.path();
        if path.is_dir() && path.join("Cargo.toml").is_file() {
            let name = entry.file_name().to_string_lossy().into_owned();
            discovered.push(name);
        }
    }
    discovered.sort();

    let mut violations = Vec::new();
    for name in &discovered {
        if !LAYER_RULES.iter().any(|r| r.crate_name == name) {
            violations.push(format!(
                "crate `crates/{name}` is missing a layer classification in xtask/src/main.rs"
            ));
        }
    }

    for rule in &LAYER_RULES {
        let manifest_path = crates_dir.join(rule.crate_name).join("Cargo.toml");
        let text = fs::read_to_string(&manifest_path)
            .map_err(|e| format!("failed to read `{}`: {e}", manifest_path.display()))?;
        let deps = parse_runtime_dependencies(&text);
        for dep in deps {
            if rule.forbid_external_deps {
                violations.push(format!(
                    "`{}` must have zero runtime dependencies, found `{dep}`",
                    rule.crate_name
                ));
                continue;
            }
            if rule.forbid_ui_deps && BANNED_UI_DEPS.contains(&dep.as_str()) {
                violations.push(format!(
                    "`{}` is framework-agnostic and must not depend on UI crate `{dep}`",
                    rule.crate_name
                ));
            }
            if dep.starts_with("iletki") && !rule.allowed_workspace_deps.contains(&dep.as_str()) {
                violations.push(format!(
                    "`{}` has forbidden workspace dependency `{dep}` (allowed: {:?})",
                    rule.crate_name, rule.allowed_workspace_deps
                ));
            }
        }
    }

    if violations.is_empty() {
        println!(
            "layers: verified {} crates against strict layer DAG",
            LAYER_RULES.len()
        );
        Ok(())
    } else {
        Err(format!(
            "architecture layer violations:\n  - {}",
            violations.join("\n  - ")
        ))
    }
}

/// Extracts dependency crate names from `[dependencies]` and `[target.*.dependencies]` sections
/// of a `Cargo.toml` manifest (ignoring `[dev-dependencies]` and `[build-dependencies]`).
fn parse_runtime_dependencies(manifest: &str) -> Vec<String> {
    let mut deps = Vec::new();
    let mut in_runtime_deps = false;
    for raw in manifest.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let header = &line[1..line.len().saturating_sub(1)].trim();
            in_runtime_deps = *header == "dependencies"
                || (header.ends_with(".dependencies")
                    && !header.ends_with("dev-dependencies")
                    && !header.ends_with("build-dependencies"));
            continue;
        }
        if !in_runtime_deps {
            continue;
        }
        if let Some((lhs, _)) = line.split_once('=') {
            let raw_key = lhs.trim();
            let crate_key = raw_key
                .split('.')
                .next()
                .unwrap_or("")
                .trim()
                .trim_matches('"')
                .trim_matches('\'');
            if !crate_key.is_empty() && !deps.iter().any(|existing| existing == crate_key) {
                deps.push(crate_key.to_string());
            }
        }
    }
    deps
}

fn doc() -> Result {
    let mut args = vec!["doc", "--no-deps", "--all-features", "--locked"];
    for name in LIBRARIES {
        args.extend(["-p", name]);
    }
    cargo(&args, &[("RUSTDOCFLAGS", "-D warnings")])
}

fn deny() -> Result {
    cargo(&["deny", "--locked", "check"], &[]).map_err(|e| {
        format!("{e}\n(install the checker once with `cargo install --locked cargo-deny`)")
    })
}

fn wasm() -> Result {
    let target = "wasm32-unknown-unknown";
    let installed = Command::new("rustup")
        .args(["target", "list", "--installed"])
        .output()
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .any(|l| l.trim() == target)
        })
        .unwrap_or(false);
    if !installed {
        return Err(format!(
            "the {target} target is missing; run `rustup target add {target}`"
        ));
    }
    let mut args = vec!["check", "--locked", "--target", target];
    for name in LIBRARIES {
        args.extend(["-p", name]);
    }
    cargo(&args, &[])
}

fn step(name: &str, f: impl FnOnce() -> Result) -> Result {
    println!("\n== {name}");
    f().map_err(|e| format!("{name} failed: {e}"))
}

fn cargo(args: &[&str], env: &[(&str, &str)]) -> Result {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let status = Command::new(&cargo)
        .args(args)
        .envs(env.iter().copied())
        .status()
        .map_err(|e| format!("could not run `{cargo}`: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("`cargo {}` exited with {status}", args.join(" ")))
    }
}
