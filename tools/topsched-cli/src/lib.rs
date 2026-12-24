//! `topsched`, the command-line tool of the topsched GPU scheduler.
//!
//! It is the main way a person runs the system and plays with it: it
//! starts a server; hands in, inspects, explains and withdraws
//! workloads; shows the cluster, its queues and its topology; runs the
//! administrator's operations; runs simulations, suites, the regression
//! gate, comparisons, sweeps and capacity studies; verifies and views
//! replays; and, with the feature `tui`, watches any of it live in the
//! terminal.
//!
//! # Conventions
//!
//! * **Commands are nouns and verbs** in a tree — `sim run`,
//!   `admin fault inject gpu` — and the root help lists them under
//!   six headings: Server, Workloads, Cluster, Admin, Simulation,
//!   Other. [`cli`] is the whole tree.
//! * **Options go anywhere.** The global options — `--endpoint`,
//!   `--token-file`, `--profile`, `--output`, `--no-color`, `-q`,
//!   `-v` — may come before or after the command.
//! * **Results go to standard output, everything else to standard
//!   error**: progress, warnings and errors. With `--output json` or
//!   `yaml` a result is one document, and so is an error, on standard
//!   error, with its kind and its exit code.
//! * **Colour only for people**: never with `--no-color`, with
//!   `NO_COLOR` set to anything, with `TERM=dumb`, or when standard
//!   output is not a terminal.
//! * **The environment is read once**, and handed in: [`run`] takes
//!   the variables as a list, and reads no other. Besides `NO_COLOR`
//!   and `TERM` it takes `TOPSCHED_ENDPOINT`, `TOPSCHED_TOKEN_FILE` and
//!   `TOPSCHED_PROFILE`, which the options of the same names override.
//! * **Durations** are a whole number and a unit — `500ms`, `30s`,
//!   `10m`, `6h`, `2d` — and **components** a kind and a number —
//!   `gpu:12`, `link:4`. See [`cli`].
//!
//! # Exit codes
//!
//! The code the process exits with says what happened, and scripts may
//! rely on it. [`exit`] has the whole table; in short: 0 success, 1 an
//! input or output failure or a bug, 2 a wrong command line, 3 not
//! found, 4 a conflict, 5 rejected or invalid, 6 unavailable, 7 not
//! allowed, 8 broken invariants, 9 the regression gate failed, 10 a
//! replay diverged, 70 not implemented yet.
//!
//! # State of the tool
//!
//! The whole command tree is here, and every command line is checked
//! as it will be. The commands themselves come one by one: one that is
//! not built yet exits 70 and says so, so that the interface can be
//! tested, and scripted against, from the start.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(missing_debug_implementations, rust_2018_idioms, unreachable_pub)]
#![warn(clippy::all)]

use std::ffi::OsString;
use std::fmt;
use std::io::Write;
use std::path::PathBuf;

pub mod cli;
pub mod exit;
// Still to come: `config` (the profiles file), `client` (connecting
// with a profile), `output` (tables, JSON and YAML), and the commands
// under `commands`: `serve`, `submit`, `explain`, `topo`, `sim` and
// `replay`, and the rest of the tree.

pub use crate::cli::{Cli, Command, Output};
pub use crate::exit::{exit_code, CliError};

/// Where a command writes: its standard output and standard error, and
/// whether standard output is a terminal.
///
/// The process's own are [`Io::process`]; a test makes one of buffers
/// with [`Io::capture`], and reads what was written afterwards.
pub struct Io {
    /// Results.
    pub stdout: Box<dyn Write + Send>,
    /// Progress, warnings and errors.
    pub stderr: Box<dyn Write + Send>,
    /// Whether standard output is a terminal: where colour and tables
    /// for people make sense.
    pub is_terminal: bool,
}

impl fmt::Debug for Io {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Io")
            .field("is_terminal", &self.is_terminal)
            .finish_non_exhaustive()
    }
}

/// What was written to an [`Io`] made by [`Io::capture`].
#[derive(Clone, Debug, Default)]
pub struct Captured {
    stdout: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
    stderr: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
}

/// A writer into a shared buffer.
struct Shared(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

impl Write for Shared {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Captured {
    fn read(buffer: &std::sync::Mutex<Vec<u8>>) -> String {
        let bytes = buffer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// What was written to standard output.
    #[must_use]
    pub fn stdout(&self) -> String {
        Self::read(&self.stdout)
    }

    /// What was written to standard error.
    #[must_use]
    pub fn stderr(&self) -> String {
        Self::read(&self.stderr)
    }
}

impl Io {
    /// The process's standard output and standard error.
    #[must_use]
    pub fn process() -> Self {
        use std::io::IsTerminal;
        Self {
            is_terminal: std::io::stdout().is_terminal(),
            stdout: Box::new(std::io::stdout()),
            stderr: Box::new(std::io::stderr()),
        }
    }

    /// Buffers in the place of the process's, and what is written to
    /// them, for tests; `is_terminal` as given.
    #[must_use]
    pub fn capture(is_terminal: bool) -> (Self, Captured) {
        let captured = Captured::default();
        let io = Self {
            stdout: Box::new(Shared(captured.stdout.clone())),
            stderr: Box::new(Shared(captured.stderr.clone())),
            is_terminal,
        };
        (io, captured)
    }
}

/// How a command is to behave, from the global options and the
/// environment together.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    /// How results are written.
    pub output: Output,
    /// Whether to write colour.
    pub color: bool,
    /// How much to say: below 0 quiet, 0 the default, above 0 more.
    pub verbosity: i8,
    /// The server, if one is named: `--endpoint`, or
    /// `TOPSCHED_ENDPOINT`.
    pub endpoint: Option<String>,
    /// The token's file, if one is named: `--token-file`, or
    /// `TOPSCHED_TOKEN_FILE`.
    pub token_file: Option<PathBuf>,
    /// The profile, if one is named: `--profile`, or
    /// `TOPSCHED_PROFILE`.
    pub profile: Option<String>,
}

impl Settings {
    /// The settings of `cli`, run with the environment `vars` and
    /// writing to a terminal or not. See
    /// [the conventions](crate#conventions).
    #[must_use]
    pub fn resolve(cli: &Cli, vars: &[(String, String)], is_terminal: bool) -> Self {
        let var = |name: &str| {
            vars.iter()
                .find(|(key, _)| key == name)
                .map(|(_, value)| value.as_str())
                .filter(|value| !value.is_empty())
        };
        let global = &cli.global;
        let color = is_terminal
            && !global.no_color
            && var("NO_COLOR").is_none()
            && var("TERM") != Some("dumb");
        let verbosity = if global.quiet {
            -1
        } else {
            i8::try_from(global.verbose).unwrap_or(i8::MAX)
        };
        Self {
            output: global.output,
            color,
            verbosity,
            endpoint: global
                .endpoint
                .clone()
                .or_else(|| var("TOPSCHED_ENDPOINT").map(str::to_owned)),
            token_file: global
                .token_file
                .clone()
                .or_else(|| var("TOPSCHED_TOKEN_FILE").map(PathBuf::from)),
            profile: global
                .profile
                .clone()
                .or_else(|| var("TOPSCHED_PROFILE").map(str::to_owned)),
        }
    }
}

/// The message of the commands of the terminal UI in a build without
/// it.
fn needs_tui(what: &str) -> CliError {
    CliError::Usage(format!(
        "{what} needs the terminal UI, and this build of topsched was made without the feature \
         \"tui\"; build it with `--features tui`"
    ))
}

/// Carries out the command of `cli`.
///
/// # Errors
///
/// What the command fails with; for a command not built yet,
/// [`CliError::NotImplemented`] with its name.
pub async fn execute(cli: Cli, settings: &Settings, io: &mut Io) -> Result<(), CliError> {
    let _ = settings;
    match &cli.command {
        Command::Sim(cli::SimCommand::Run(run)) if run.viz && !cfg!(feature = "tui") => {
            Err(needs_tui("sim run --viz"))
        }
        Command::Replay(cli::ReplayCommand::View(_)) if !cfg!(feature = "tui") => {
            Err(needs_tui("replay view"))
        }
        Command::Version => {
            writeln!(io.stdout, "topsched {}", env!("CARGO_PKG_VERSION"))?;
            if settings.verbosity >= 0 {
                for (part, version) in [
                    ("topsched-core", topsched_runtime::core::VERSION),
                    ("topsched-runtime", topsched_runtime::VERSION),
                    ("topsched-sim", topsched_sim::VERSION),
                ] {
                    writeln!(io.stdout, "  {part} {version}")?;
                }
                let tui = if cfg!(feature = "tui") {
                    "with"
                } else {
                    "without"
                };
                writeln!(io.stdout, "  {tui} the terminal UI")?;
            }
            Ok(())
        }
        command => Err(CliError::NotImplemented(command.name())),
    }
}

/// Writes `error` to standard error: as text, or with `--output json`
/// or `yaml` as one document with its kind and its exit code.
fn report(error: &CliError, settings: Option<&Settings>, io: &mut Io) {
    let output = settings.map_or(Output::Table, |settings| settings.output);
    let code = exit_code(error);
    let written = match output {
        Output::Json | Output::Yaml => {
            let document = serde_json::json!({
                "error": {
                    "kind": error.kind(),
                    "message": error.to_string(),
                    "details": error.details(),
                    "exit_code": code,
                }
            });
            let text = if output == Output::Json {
                serde_json::to_string_pretty(&document).map_err(|e| e.to_string())
            } else {
                serde_norway::to_string(&document).map_err(|e| e.to_string())
            };
            text.map(|text| writeln!(io.stderr, "{}", text.trim_end()))
        }
        Output::Table | Output::Wide => {
            let mut text = match error {
                // The parser's message has its own `error:`.
                CliError::Usage(message) if message.starts_with("error:") => message.clone(),
                error => format!("error: {error}"),
            };
            for line in error.details() {
                text.push_str("\n  - ");
                text.push_str(line);
            }
            Ok(writeln!(io.stderr, "{text}"))
        }
    };
    // Standard error that cannot be written to cannot be told so.
    let _ = written;
    let _ = io.stderr.flush();
}

/// Runs the command line `args` — the program's name first — with the
/// environment `vars`, writing to `io`, and returns the code to exit
/// with: 0, or [`exit_code`] of what went wrong, which has been
/// written to standard error.
///
/// `--help` and `--version` write to standard output and return 0; a
/// command line the parser refuses writes its message and returns 2.
pub async fn run<I, T>(args: I, vars: Vec<(String, String)>, io: &mut Io) -> i32
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let cli = match cli::parse(args) {
        Ok(cli) => cli,
        Err(error) => {
            use clap::error::ErrorKind;
            let shown = matches!(
                error.kind(),
                ErrorKind::DisplayHelp
                    | ErrorKind::DisplayVersion
                    | ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
            );
            if shown && error.kind() != ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand {
                let _ = write!(io.stdout, "{}", error.render());
                let _ = io.stdout.flush();
                return exit::SUCCESS;
            }
            let error = CliError::from(error);
            report(&error, None, io);
            return exit_code(&error);
        }
    };
    let settings = Settings::resolve(&cli, &vars, io.is_terminal);
    let outcome = execute(cli, &settings, io).await;
    let _ = io.stdout.flush();
    match outcome {
        Ok(()) => exit::SUCCESS,
        Err(error) => {
            report(&error, Some(&settings), io);
            exit_code(&error)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vars(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect()
    }

    fn settings(args: &[&str], env: &[(&str, &str)], is_terminal: bool) -> Settings {
        let cli = cli::parse(args).expect("a command line");
        Settings::resolve(&cli, &vars(env), is_terminal)
    }

    #[test]
    fn colour_is_for_terminals_that_want_it() {
        let colour = |args: &[&str], env: &[(&str, &str)], terminal: bool| {
            settings(args, env, terminal).color
        };
        let version = ["topsched", "version"];
        assert!(colour(&version, &[], true));
        assert!(!colour(&version, &[], false), "not to a pipe");
        assert!(!colour(&["topsched", "version", "--no-color"], &[], true));
        assert!(!colour(&version, &[("NO_COLOR", "1")], true));
        assert!(
            colour(&version, &[("NO_COLOR", "")], true),
            "an empty NO_COLOR is not set"
        );
        assert!(!colour(&version, &[("TERM", "dumb")], true));
        assert!(colour(&version, &[("TERM", "xterm-256color")], true));
    }

    #[test]
    fn the_options_override_the_environment() {
        let env = [
            ("TOPSCHED_ENDPOINT", "http://from-env:50051"),
            ("TOPSCHED_PROFILE", "staging"),
            ("TOPSCHED_TOKEN_FILE", "/run/token"),
        ];
        let from_env = settings(&["topsched", "version"], &env, false);
        assert_eq!(from_env.endpoint.as_deref(), Some("http://from-env:50051"));
        assert_eq!(from_env.profile.as_deref(), Some("staging"));
        assert_eq!(from_env.token_file, Some(PathBuf::from("/run/token")));
        let given = settings(
            &[
                "topsched",
                "version",
                "--endpoint",
                "http://given:1",
                "--profile",
                "prod",
            ],
            &env,
            false,
        );
        assert_eq!(given.endpoint.as_deref(), Some("http://given:1"));
        assert_eq!(given.profile.as_deref(), Some("prod"));
        let neither = settings(&["topsched", "version"], &[], false);
        assert_eq!(
            (neither.endpoint, neither.profile, neither.token_file),
            (None, None, None)
        );
    }

    #[test]
    fn verbosity_is_quiet_or_counted() {
        assert_eq!(settings(&["topsched", "version"], &[], false).verbosity, 0);
        assert_eq!(
            settings(&["topsched", "-q", "version"], &[], false).verbosity,
            -1
        );
        assert_eq!(
            settings(&["topsched", "version", "-vvv"], &[], false).verbosity,
            3
        );
        assert_eq!(
            settings(&["topsched", "-v", "version", "-v"], &[], false).verbosity,
            2
        );
    }
}
