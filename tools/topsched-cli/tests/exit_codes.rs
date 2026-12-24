//! The exit-code contract: every [`CliError`] has its code, pinned
//! here, and the binary exits with them — 2 for every command line
//! the parse table refuses, 70 for a command not built yet.

mod support;

use std::process::Command as Process;

use support::table::{table, words, Expected};
use topsched_cli::{exit_code, CliError, Io};
use topsched_runtime::client::ClientError;
use topsched_runtime::core::model::reasons::{Reason, ReasonCode};
use topsched_sim::simulator::SimError;

/// One error of every variant, with the code it is to give.
///
/// [`CliError::variant_index`] names every variant without a wildcard:
/// a variant added to [`CliError`] has a place there before it
/// compiles, and is then missing here, which the test says.
fn pinned() -> Vec<(CliError, i32)> {
    let every = vec![
        (CliError::Internal("a bug".into()), 1),
        (CliError::Io("disk full".into()), 1),
        (CliError::Usage("error: no such command".into()), 2),
        (CliError::Config("no profile 'prod'".into()), 2),
        (CliError::NotFound("workload train-1".into()), 3),
        (
            CliError::Conflict("workload train-1 already exists".into()),
            4,
        ),
        (
            CliError::Rejected {
                message: "no NVLink domain fits".into(),
                reasons: vec!["NO_NVLINK_DOMAIN_FITS".into()],
            },
            5,
        ),
        (
            CliError::Invalid {
                path: "roles[0].gpus".into(),
                message: "must be above zero".into(),
            },
            5,
        ),
        (CliError::Unavailable("connection refused".into()), 6),
        (CliError::Auth("permission denied".into()), 7),
        (CliError::Violations(3), 8),
        (CliError::GateFailed("utilisation fell by 4 %".into()), 9),
        (CliError::Divergence("at event 1200".into()), 10),
        (CliError::NotImplemented("sim run"), 70),
    ];
    // Every variant, once. `variant_index` matches every variant
    // without a wildcard, so a new variant does not compile until it
    // has a place — and then is not pinned here, and this fails.
    let mut seen = [false; CliError::VARIANTS];
    for (error, _) in &every {
        let place = error.variant_index();
        assert!(!seen[place], "{error:?} twice");
        seen[place] = true;
    }
    assert!(
        seen.iter().all(|seen| *seen),
        "a variant has no pinned code"
    );
    every
}

/// The measurement the crate is held to: the code of every variant of
/// [`CliError`] — 100 % of them — is the one the contract gives.
#[test]
fn every_error_exits_with_its_pinned_code() {
    let every = pinned();
    for (error, code) in &every {
        assert_eq!(exit_code(error), *code, "{error:?}");
        assert_eq!(error.exit_code(), *code);
        assert!(!error.to_string().is_empty());
        assert!(!error.kind().is_empty());
    }
    println!(
        "{} of {} variants exit with their pinned code",
        every.len(),
        CliError::VARIANTS
    );
    assert_eq!(every.len(), CliError::VARIANTS);
    // The codes of the contract, and no other.
    let codes: std::collections::BTreeSet<i32> = every.iter().map(|(_, code)| *code).collect();
    assert_eq!(
        codes.into_iter().collect::<Vec<_>>(),
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 70]
    );
    // Success is 0.
    assert_eq!(topsched_cli::exit::SUCCESS, 0);
}

#[test]
fn the_errors_of_the_client_keep_their_meaning() {
    let cases: Vec<(ClientError, CliError)> = vec![
        (
            ClientError::InvalidArgument {
                path: "spec.queue".into(),
                message: "no such queue".into(),
            },
            CliError::Invalid {
                path: "spec.queue".into(),
                message: "no such queue".into(),
            },
        ),
        (
            ClientError::NotFound {
                kind: "workload".into(),
                id: "train-1".into(),
            },
            CliError::NotFound("workload train-1".into()),
        ),
        (
            ClientError::AlreadyExists {
                kind: "workload".into(),
                id: "train-1".into(),
            },
            CliError::Conflict("workload train-1 already exists".into()),
        ),
        (
            ClientError::FailedPrecondition {
                message: "it does not fit".into(),
                reasons: vec![
                    Reason::new(ReasonCode::NoNvlinkDomainFits)
                        .with_detail("largest free group is 4")
                        .with_count(3),
                    Reason::new(ReasonCode::QuotaExceeded),
                ],
            },
            CliError::Rejected {
                message: "it does not fit".into(),
                reasons: vec![
                    "NO_NVLINK_DOMAIN_FITS: largest free group is 4 (x3)".into(),
                    "QUOTA_EXCEEDED".into(),
                ],
            },
        ),
        (
            ClientError::Conflict("revision moved".into()),
            CliError::Conflict("conflict: revision moved".into()),
        ),
        (
            ClientError::Unauthenticated,
            CliError::Auth("authentication required".into()),
        ),
        (
            ClientError::PermissionDenied,
            CliError::Auth("permission denied".into()),
        ),
        (
            ClientError::Unavailable("draining".into()),
            CliError::Unavailable("draining".into()),
        ),
        (
            ClientError::NotLeader,
            CliError::Unavailable("the server is not the leader".into()),
        ),
        (
            ClientError::Transport("connection refused".into()),
            CliError::Unavailable("transport: connection refused".into()),
        ),
        (
            ClientError::TooSlow {
                resume_from: Some(7),
            },
            CliError::Unavailable(
                "too slow: the server ended the stream; resume from cycle 7".into(),
            ),
        ),
        (
            ClientError::Internal {
                request_id: Some("node-a-9".into()),
            },
            CliError::Internal("the server failed (request ID node-a-9)".into()),
        ),
    ];
    for (from, to) in cases {
        assert_eq!(CliError::from(from.clone()), to, "{from:?}");
    }
}

#[test]
fn the_errors_of_the_simulator_keep_their_meaning() {
    let cases: Vec<(SimError, CliError)> = vec![
        (
            SimError::Scenario {
                path: "metrics.sample_every_ms".into(),
                message: "must be above zero".into(),
            },
            CliError::Invalid {
                path: "metrics.sample_every_ms".into(),
                message: "must be above zero".into(),
            },
        ),
        (
            SimError::Trace {
                line: 12,
                message: "no gpus".into(),
            },
            CliError::Invalid {
                path: "line 12".into(),
                message: "no gpus".into(),
            },
        ),
        (
            SimError::Io("scenarios/x.yaml: not found".into()),
            CliError::Io("scenarios/x.yaml: not found".into()),
        ),
        (
            SimError::InvariantViolated(Vec::new()),
            CliError::Violations(0),
        ),
        (
            SimError::Divergence {
                event_index: 1_200,
                detail: "entry 3 differs".into(),
            },
            CliError::Divergence("at event 1200: entry 3 differs".into()),
        ),
        (
            SimError::Runtime("refused".into()),
            CliError::Internal("runtime: refused".into()),
        ),
    ];
    for (from, to) in cases {
        assert_eq!(CliError::from(from.clone()), to, "{from:?}");
    }
}

#[test]
fn the_errors_of_files_and_formats_keep_their_meaning() {
    let missing = std::io::Error::new(std::io::ErrorKind::NotFound, "no such file");
    assert!(matches!(CliError::from(missing), CliError::NotFound(_)));
    let denied = std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied");
    assert_eq!(CliError::from(denied), CliError::Io("denied".into()));
    // JSON and YAML that cannot be read are invalid, where they are.
    let json = serde_json::from_str::<serde_json::Value>("{\n  \"a\": }").unwrap_err();
    let CliError::Invalid { path, .. } = CliError::from(json) else {
        panic!("not invalid");
    };
    assert_eq!(path, "line 2 column 8");
    let yaml = serde_norway::from_str::<serde_json::Value>("a: [1,\n").unwrap_err();
    assert!(
        matches!(CliError::from(yaml), CliError::Invalid { path, .. } if path.starts_with("line "))
    );
    // A profiles file that cannot be read is a configuration.
    let toml = toml::from_str::<toml::Table>("endpoint = ").unwrap_err();
    assert!(matches!(CliError::from(toml), CliError::Config(_)));
}

// ---------------------------------------------------------------------
// The binary
// ---------------------------------------------------------------------

/// Runs the binary on `args`, and returns its exit code with what it
/// wrote to standard output and standard error.
fn binary(args: &[String]) -> (i32, String, String) {
    let output = Process::new(env!("CARGO_BIN_EXE_topsched"))
        .args(args)
        .env_remove("NO_COLOR")
        .output()
        .expect("the binary runs");
    (
        output.status.code().expect("an exit code, not a signal"),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// The measurement the crate is held to: the binary exits with 2 for
/// every command line the parse table refuses — and says why on
/// standard error, with nothing on standard output.
#[test]
fn the_binary_exits_2_for_every_line_the_table_refuses() {
    let refused: Vec<(String, &'static str)> = table()
        .into_iter()
        .filter_map(|(line, expected)| match expected {
            Expected::Refused(said) => Some((line, said)),
            Expected::Parsed(_) => None,
        })
        .collect();
    let mut exited_2 = 0;
    for (line, said) in &refused {
        let args = words(line);
        let (code, stdout, stderr) = binary(&args[1..]);
        assert_eq!(code, 2, "`topsched {line}` exited {code}:\n{stderr}");
        assert!(
            stdout.is_empty(),
            "`topsched {line}` wrote to standard output:\n{stdout}"
        );
        assert!(stderr.contains(said), "`topsched {line}`: {stderr}");
        exited_2 += 1;
    }
    println!(
        "{exited_2} of {} refused command lines exit 2",
        refused.len()
    );
    assert_eq!(exited_2, refused.len());
    assert!(refused.len() >= 30);
}

#[test]
fn an_unknown_command_exits_2_and_one_not_built_exits_70() {
    let (code, stdout, stderr) = binary(&["frobnicate".into()]);
    assert_eq!(code, 2);
    assert!(stdout.is_empty());
    assert!(
        stderr.contains("unrecognized subcommand 'frobnicate'"),
        "{stderr}"
    );

    for line in [
        "sim run nvl72-mixed",
        "cluster status",
        "admin fault inject gpu 3",
        "replay verify r.json",
    ] {
        let args = words(line);
        let (code, stdout, stderr) = binary(&args[1..]);
        let name = line.rsplit_once(' ').map_or(line, |(head, _)| head);
        assert_eq!(code, 70, "`topsched {line}`: {stderr}");
        assert!(stdout.is_empty());
        let named = if line.starts_with("admin") {
            "admin fault inject gpu"
        } else {
            name
        };
        let named = if line.starts_with("cluster") {
            "cluster status"
        } else {
            named
        };
        assert!(
            stderr.contains(&format!("`topsched {named}` is not implemented yet")),
            "`topsched {line}`: {stderr}"
        );
    }
    // With --output json, the error is a document with its code.
    let (code, _, stderr) = binary(&[
        "--output".into(),
        "json".into(),
        "cluster".into(),
        "status".into(),
    ]);
    assert_eq!(code, 70);
    let document: serde_json::Value =
        serde_json::from_str(&stderr).expect("JSON on standard error");
    assert_eq!(document["error"]["kind"], "not_implemented");
    assert_eq!(document["error"]["exit_code"], 70);

    // Help, the version and a command that is built exit 0.
    for args in [
        vec!["--help"],
        vec!["sim", "run", "-h"],
        vec!["--version"],
        vec!["version"],
        vec!["help", "sim"],
    ] {
        let args: Vec<String> = args.iter().map(|word| (*word).to_owned()).collect();
        let (code, stdout, stderr) = binary(&args);
        assert_eq!(code, 0, "{args:?}: {stderr}");
        assert!(!stdout.is_empty() && stderr.is_empty(), "{args:?}");
    }
    // Nothing at all is a usage error: the help, on standard error.
    let (code, stdout, stderr) = binary(&[]);
    assert_eq!(code, 2);
    assert!(
        stdout.is_empty() && stderr.contains("Usage: topsched"),
        "{stderr}"
    );
}

/// `run` returns what the binary exits with, and writes where it does.
#[test]
fn run_writes_where_the_binary_does() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let run = |args: &[&str]| {
        let (mut io, captured) = Io::capture(false);
        let mut all = vec!["topsched"];
        all.extend_from_slice(args);
        let code = runtime.block_on(topsched_cli::run(all, Vec::new(), &mut io));
        (code, captured.stdout(), captured.stderr())
    };
    let (code, stdout, stderr) = run(&["version"]);
    assert_eq!((code, stderr.as_str()), (0, ""));
    assert!(stdout.starts_with("topsched 0.1.0\n"), "{stdout}");
    let (code, stdout, _) = run(&["version", "-q"]);
    assert_eq!((code, stdout.as_str()), (0, "topsched 0.1.0\n"));
    let (code, stdout, stderr) = run(&["sim", "gate", "regression"]);
    assert_eq!((code, stdout.as_str()), (70, ""));
    assert_eq!(
        stderr,
        "error: `topsched sim gate` is not implemented yet\n"
    );
    let (code, _, stderr) = run(&["--output", "yaml", "sim", "gate", "regression"]);
    assert_eq!(code, 70);
    assert!(
        stderr.contains("kind: not_implemented") && stderr.contains("exit_code: 70"),
        "{stderr}"
    );
    let (code, _, stderr) = run(&["sim", "run", "x", "--horizon", "5w"]);
    assert_eq!(code, 2);
    assert!(stderr.starts_with("error: invalid value '5w'"), "{stderr}");
}

/// In a build without the terminal UI, its commands are refused with a
/// usage error that names the feature — not as commands that do not
/// exist.
#[cfg(not(feature = "tui"))]
#[test]
fn without_the_terminal_ui_its_commands_name_the_feature() {
    for line in ["sim run nvl72-mixed --viz", "replay view r.json"] {
        let args = words(line);
        let (code, stdout, stderr) = binary(&args[1..]);
        assert_eq!(code, 2, "`topsched {line}`: {stderr}");
        assert!(stdout.is_empty());
        assert!(
            stderr.contains("the feature \"tui\""),
            "`topsched {line}`: {stderr}"
        );
    }
    // Hidden from the help.
    let (_, help, _) = binary(&["sim".into(), "run".into(), "--help".into()]);
    assert!(!help.contains("--viz"), "{help}");
    let (_, help, _) = binary(&["replay".into(), "--help".into()]);
    assert!(!help.contains("  view "), "{help}");
}
