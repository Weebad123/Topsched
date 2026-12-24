//! The help of every command, against its golden file: any change of
//! the interface — a command, an option, a word of help — shows in
//! review as a change of these files.
//!
//! The files are in `tests/golden/help/`, one for the root and one for
//! every command of the tree, named by the command's words:
//! `sim.run.golden`. After a change that is meant to move things,
//! rewrite them with `UPDATE_GOLDEN=1 cargo test -p topsched-cli --test
//! help` and read the difference.
//!
//! The help is `--help`, the long one, rendered through `run` as the
//! binary renders it, to a standard output that is no terminal: no
//! colour, and no wrapping.

use std::collections::BTreeSet;
use std::path::PathBuf;

use clap::CommandFactory;

use topsched_cli::cli::Cli;
use topsched_cli::Io;
use topsched_testkit::golden::Golden;

/// Every command of the tree, by its words, the root first; hidden
/// ones too.
fn every_command() -> Vec<Vec<String>> {
    fn walk(cmd: &clap::Command, path: &[String], out: &mut Vec<Vec<String>>) {
        out.push(path.to_vec());
        for sub in cmd.get_subcommands() {
            let mut next = path.to_vec();
            next.push(sub.get_name().to_owned());
            walk(sub, &next, out);
        }
    }
    let mut out = Vec::new();
    walk(&Cli::command(), &[], &mut out);
    out
}

/// What `topsched <path> --help` writes, and its exit code.
fn help(path: &[String]) -> (i32, String, String) {
    let (mut io, captured) = Io::capture(false);
    let mut args = vec!["topsched".to_owned()];
    args.extend(path.iter().cloned());
    args.push("--help".to_owned());
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("a runtime");
    let code = runtime.block_on(topsched_cli::run(args, Vec::new(), &mut io));
    (code, captured.stdout(), captured.stderr())
}

/// The measurement the crate is held to: the help of the root and of
/// every command — more than forty — is what its golden file says.
#[test]
fn every_commands_help_matches_its_golden_file() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/help");
    let commands = every_command();
    let mut matched = 0;
    let mut names = BTreeSet::new();
    for path in &commands {
        let name = if path.is_empty() {
            "topsched".to_owned()
        } else {
            path.join(".")
        };
        assert!(names.insert(name.clone()), "{name} twice");
        let (code, stdout, stderr) = help(path);
        assert_eq!(code, 0, "{name}: {stderr}");
        assert!(stderr.is_empty(), "{name}: {stderr}");
        assert!(stdout.contains("Usage: topsched"), "{name}");
        // Plain text: no escape sequence of a terminal.
        assert!(!stdout.contains('\u{1b}'), "{name} has colour");
        Golden::new(&dir, &name).assert_eq_text(&stdout);
        matched += 1;
    }
    println!(
        "{matched} of {} helps match their golden files",
        commands.len()
    );
    assert_eq!(matched, commands.len());
    assert!(matched >= 40, "only {matched} helps");
    // No file is left over from a command that is gone.
    let on_disk: BTreeSet<String> = std::fs::read_dir(&dir)
        .expect("the golden directory")
        .filter_map(|entry| {
            let name = entry.ok()?.file_name().into_string().ok()?;
            name.strip_suffix(".golden").map(str::to_owned)
        })
        .collect();
    let stale: Vec<&String> = on_disk.difference(&names).collect();
    assert!(stale.is_empty(), "golden files of no command: {stale:?}");
}

/// What every help says, beside matching its file: an explanation of
/// every command and of every option.
#[test]
fn every_command_and_option_has_help() {
    fn check(cmd: &clap::Command, path: &str) {
        assert!(
            cmd.get_about().is_some() || path.is_empty(),
            "`topsched {path}` has no help"
        );
        for arg in cmd.get_arguments() {
            let id = arg.get_id().as_str();
            if ["help", "version"].contains(&id) {
                continue;
            }
            assert!(
                arg.get_help().is_some(),
                "`topsched {path}`: {id} has no help"
            );
        }
        for sub in cmd.get_subcommands() {
            let name = format!("{path} {}", sub.get_name());
            check(sub, name.trim());
        }
    }
    check(&Cli::command(), "");
}

/// The root help lists the commands under their six headings, each
/// command once, with its help.
#[test]
fn the_root_help_groups_the_commands_under_headings() {
    let (_, root, _) = help(&[]);
    let headings = [
        "Server:",
        "Workloads:",
        "Cluster:",
        "Admin:",
        "Simulation:",
        "Other:",
    ];
    let mut at = 0;
    for heading in headings {
        let found = root[at..]
            .find(&format!("\n{heading}\n"))
            .unwrap_or_else(|| panic!("{heading}"));
        at += found + 1;
    }
    for (_, names) in topsched_cli::cli::GROUPS {
        for name in names {
            assert_eq!(
                root.matches(&format!("\n  {name} ")).count(),
                1,
                "{name} is not listed once"
            );
        }
    }
    // Not also in clap's own list.
    assert!(!root.contains("Commands:"));
    // The terminal UI's commands are there, in a build with it.
    let (_, run, _) = help(&["sim".to_owned(), "run".to_owned()]);
    assert!(run.contains("--viz"));
    let (_, replay, _) = help(&["replay".to_owned()]);
    assert!(replay.contains("  view "));
}
