//! What can go wrong, and the exit code each thing gives.
//!
//! Every command returns a [`CliError`] when it fails, and the process
//! exits with [`exit_code`] of it. The codes are a contract: scripts
//! branch on them, and `tests/exit_codes.rs` pins every one.
//!
//! | Code | Meaning | Variants |
//! | ---: | --- | --- |
//! | 0 | Success. | — |
//! | 1 | Something failed that is nobody's input: a file could not be read or written, or a bug. | [`Io`](CliError::Io), [`Internal`](CliError::Internal) |
//! | 2 | The command line is wrong. | [`Usage`](CliError::Usage), and every error of the parser |
//! | 3 | What the command names does not exist. | [`NotFound`](CliError::NotFound) |
//! | 4 | It exists already, or another change got there first. | [`Conflict`](CliError::Conflict) |
//! | 5 | The request is understood, and refused: the scheduler will not, or the input is invalid. | [`Rejected`](CliError::Rejected), [`Invalid`](CliError::Invalid) |
//! | 6 | The server cannot be reached, or cannot answer now. | [`Unavailable`](CliError::Unavailable) |
//! | 7 | The server does not know the caller, or will not let it. | [`Auth`](CliError::Auth) |
//! | 8 | A simulation broke an invariant of the scheduler. | [`Violations`](CliError::Violations) |
//! | 9 | The regression gate found a regression. | [`GateFailed`](CliError::GateFailed) |
//! | 10 | A replay parted from its recording. | [`Divergence`](CliError::Divergence) |
//! | 70 | The command exists and is not built yet. | [`NotImplemented`](CliError::NotImplemented) |
//!
//! A configuration that cannot be used — a profile that is not there,
//! a profiles file that cannot be read — is [`Config`](CliError::Config),
//! and exits 2 with the usage errors: what is wrong is how the tool is
//! being called.

use thiserror::Error;

use topsched_runtime::client::ClientError;
use topsched_sim::simulator::SimError;

/// Why a command failed. See [the module documentation](self) for the
/// exit code of each.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum CliError {
    /// The command line is wrong: a command, an option or a value the
    /// tool does not take. The text is the whole message, usage
    /// included.
    #[error("{0}")]
    Usage(String),

    /// The configuration cannot be used: a profile that is not there,
    /// a profiles file that cannot be read, a setting without a value.
    #[error("configuration: {0}")]
    Config(String),

    /// What the command names does not exist: a workload, a queue, a
    /// scenario, a file. The text names it.
    #[error("{0} not found")]
    NotFound(String),

    /// What the command would create exists already, or a concurrent
    /// change got there first.
    #[error("{0}")]
    Conflict(String),

    /// The scheduler understood the request and refused it, with the
    /// obstacles it met, each in a line.
    #[error("rejected: {message}")]
    Rejected {
        /// What stands in the way.
        message: String,
        /// The obstacles scheduling met, most important first.
        reasons: Vec<String>,
    },

    /// The server cannot be reached, or cannot answer now.
    #[error("unavailable: {0}")]
    Unavailable(String),

    /// The server does not know the caller, or will not let it do
    /// this.
    #[error("{0}")]
    Auth(String),

    /// An input is invalid: a field of a request, of a scenario, of a
    /// file. `path` is the dotted path of the field at fault; empty if
    /// no one field is.
    #[error("{}", invalid(path, message))]
    Invalid {
        /// The field at fault.
        path: String,
        /// What is wrong with it.
        message: String,
    },

    /// A simulation broke invariants of the scheduler: this many.
    #[error("the run broke {} invariant{}", .0, if *.0 == 1 { "" } else { "s" })]
    Violations(u32),

    /// The regression gate found a regression; says what.
    #[error("the regression gate failed: {0}")]
    GateFailed(String),

    /// A replay did not do what the run it replays did; says where.
    #[error("the replay diverged: {0}")]
    Divergence(String),

    /// A file could not be read or written, or the terminal could not
    /// be used; says which and why.
    #[error("i/o: {0}")]
    Io(String),

    /// The command exists and is not built yet: its name, `sim run`.
    #[error("`topsched {0}` is not implemented yet")]
    NotImplemented(&'static str),

    /// Something went wrong that is no one's input: a bug, here or in
    /// the server.
    #[error("internal error: {0}")]
    Internal(String),
}

fn invalid(path: &str, message: &str) -> String {
    if path.is_empty() {
        format!("invalid: {message}")
    } else {
        format!("invalid {path}: {message}")
    }
}

/// The exit code of success.
pub const SUCCESS: i32 = 0;

/// The exit code of a wrong command line: of [`CliError::Usage`], and
/// of every error of the parser.
pub const USAGE: i32 = 2;

/// The exit code of [`CliError::NotImplemented`]: `EX_SOFTWARE` of
/// `sysexits.h`.
pub const NOT_IMPLEMENTED: i32 = 70;

/// The code the process exits with for `error`. See
/// [the module documentation](self).
#[must_use]
pub const fn exit_code(error: &CliError) -> i32 {
    match error {
        CliError::Internal(_) | CliError::Io(_) => 1,
        CliError::Usage(_) | CliError::Config(_) => USAGE,
        CliError::NotFound(_) => 3,
        CliError::Conflict(_) => 4,
        CliError::Rejected { .. } | CliError::Invalid { .. } => 5,
        CliError::Unavailable(_) => 6,
        CliError::Auth(_) => 7,
        CliError::Violations(_) => 8,
        CliError::GateFailed(_) => 9,
        CliError::Divergence(_) => 10,
        CliError::NotImplemented(_) => NOT_IMPLEMENTED,
    }
}

impl CliError {
    /// The exit code of the error: [`exit_code`].
    #[must_use]
    pub const fn exit_code(&self) -> i32 {
        exit_code(self)
    }

    /// The kind of the error in a word, as `--output json` writes it:
    /// `not_found`, `not_implemented`.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Usage(_) => "usage",
            Self::Config(_) => "config",
            Self::NotFound(_) => "not_found",
            Self::Conflict(_) => "conflict",
            Self::Rejected { .. } => "rejected",
            Self::Unavailable(_) => "unavailable",
            Self::Auth(_) => "auth",
            Self::Invalid { .. } => "invalid",
            Self::Violations(_) => "violations",
            Self::GateFailed(_) => "gate_failed",
            Self::Divergence(_) => "divergence",
            Self::Io(_) => "io",
            Self::NotImplemented(_) => "not_implemented",
            Self::Internal(_) => "internal",
        }
    }

    /// How many variants there are: what a test that pins a code for
    /// every one counts to.
    pub const VARIANTS: usize = 14;

    /// The place of the error's variant among all of them, from 0 to
    /// [`VARIANTS`](Self::VARIANTS) − 1, in the order of the
    /// declaration.
    ///
    /// The `match` here has no wildcard: a variant added to the enum
    /// does not compile until it has a place, and a test that pins a
    /// code for every place then wants one for it. The enum is
    /// `non_exhaustive`, so outside the crate this is how its variants
    /// are counted.
    #[must_use]
    pub const fn variant_index(&self) -> usize {
        match self {
            Self::Usage(_) => 0,
            Self::Config(_) => 1,
            Self::NotFound(_) => 2,
            Self::Conflict(_) => 3,
            Self::Rejected { .. } => 4,
            Self::Unavailable(_) => 5,
            Self::Auth(_) => 6,
            Self::Invalid { .. } => 7,
            Self::Violations(_) => 8,
            Self::GateFailed(_) => 9,
            Self::Divergence(_) => 10,
            Self::Io(_) => 11,
            Self::NotImplemented(_) => 12,
            Self::Internal(_) => 13,
        }
    }

    /// The lines to print after the message: the obstacles of a
    /// rejection; nothing for the others.
    #[must_use]
    pub fn details(&self) -> &[String] {
        match self {
            Self::Rejected { reasons, .. } => reasons,
            _ => &[],
        }
    }
}

// ---------------------------------------------------------------------
// From the errors of the layers below
// ---------------------------------------------------------------------

impl From<ClientError> for CliError {
    /// The client's error by its variant: what the server refused
    /// keeps its meaning, and what went wrong on the way is
    /// [`Unavailable`](CliError::Unavailable).
    fn from(error: ClientError) -> Self {
        match error {
            ClientError::InvalidArgument { path, message } => Self::Invalid { path, message },
            ClientError::NotFound { kind, id } => Self::NotFound(named(&kind, &id)),
            ClientError::AlreadyExists { kind, id } => {
                Self::Conflict(format!("{} already exists", named(&kind, &id)))
            }
            ClientError::FailedPrecondition { message, reasons } => Self::Rejected {
                message,
                reasons: reasons
                    .iter()
                    .map(|reason| {
                        let mut line = reason.code.to_string();
                        if !reason.detail.is_empty() {
                            line.push_str(": ");
                            line.push_str(&reason.detail);
                        }
                        if reason.count > 1 {
                            line.push_str(&format!(" (x{})", reason.count));
                        }
                        line
                    })
                    .collect(),
            },
            ClientError::Conflict(message) => Self::Conflict(format!("conflict: {message}")),
            error @ (ClientError::Unauthenticated | ClientError::PermissionDenied) => {
                Self::Auth(error.to_string())
            }
            error @ (ClientError::Unavailable(_)
            | ClientError::NotLeader
            | ClientError::TooSlow { .. }
            | ClientError::Transport(_)) => Self::Unavailable(strip(&error.to_string())),
            error => Self::Internal(error.to_string()),
        }
    }
}

/// `kind id`, or `id` alone if there is no kind.
fn named(kind: &str, id: &str) -> String {
    if kind.is_empty() {
        id.to_owned()
    } else {
        format!("{kind} {id}")
    }
}

/// A message without the `unavailable: ` the client's own text may
/// begin with, which the [`CliError::Unavailable`] message has already.
fn strip(text: &str) -> String {
    text.strip_prefix("unavailable: ")
        .unwrap_or(text)
        .to_owned()
}

impl From<SimError> for CliError {
    /// The simulator's error by its variant: a scenario or a trace
    /// that is wrong is [`Invalid`](CliError::Invalid), broken
    /// invariants are [`Violations`](CliError::Violations), a replay
    /// that parted is [`Divergence`](CliError::Divergence).
    fn from(error: SimError) -> Self {
        match error {
            SimError::Scenario { path, message } => Self::Invalid { path, message },
            SimError::Trace { line, message } => Self::Invalid {
                path: format!("line {line}"),
                message,
            },
            SimError::Io(message) => Self::Io(message),
            SimError::InvariantViolated(violations) => {
                Self::Violations(u32::try_from(violations.len()).unwrap_or(u32::MAX))
            }
            SimError::Divergence {
                event_index,
                detail,
            } => Self::Divergence(format!("at event {event_index}: {detail}")),
            error => Self::Internal(error.to_string()),
        }
    }
}

#[cfg(feature = "tui")]
impl From<topsched_viz::VizError> for CliError {
    /// The visualisation's error by its variant: a source that cannot
    /// be reached is [`Unavailable`](CliError::Unavailable), something
    /// asked about that is not there [`NotFound`](CliError::NotFound),
    /// a terminal that cannot be used [`Io`](CliError::Io), and an
    /// export asked for what it does not do [`Usage`](CliError::Usage).
    fn from(error: topsched_viz::VizError) -> Self {
        use topsched_viz::VizError;
        match error {
            VizError::Client(message) => Self::Unavailable(message),
            VizError::UnknownEntity(what) => Self::NotFound(what),
            VizError::Io(message) | VizError::Terminal(message) => Self::Io(message),
            VizError::Export(message) => Self::Usage(message),
            error => Self::Internal(error.to_string()),
        }
    }
}

impl From<std::io::Error> for CliError {
    /// A file that is not there is [`NotFound`](CliError::NotFound);
    /// any other error of input or output is [`Io`](CliError::Io).
    fn from(error: std::io::Error) -> Self {
        match error.kind() {
            std::io::ErrorKind::NotFound => Self::NotFound(format!("a file ({error})")),
            _ => Self::Io(error.to_string()),
        }
    }
}

impl From<serde_json::Error> for CliError {
    /// JSON that cannot be read is invalid input, at its line and
    /// column; one that cannot be written is a bug.
    fn from(error: serde_json::Error) -> Self {
        match error.classify() {
            serde_json::error::Category::Io => Self::Io(error.to_string()),
            serde_json::error::Category::Syntax
            | serde_json::error::Category::Data
            | serde_json::error::Category::Eof => Self::Invalid {
                path: format!("line {} column {}", error.line(), error.column()),
                message: error.to_string(),
            },
        }
    }
}

impl From<serde_norway::Error> for CliError {
    /// YAML that cannot be read is invalid input, at its line if the
    /// parser says.
    fn from(error: serde_norway::Error) -> Self {
        let path = error.location().map_or_else(String::new, |at| {
            format!("line {} column {}", at.line(), at.column())
        });
        Self::Invalid {
            path,
            message: error.to_string(),
        }
    }
}

impl From<toml::de::Error> for CliError {
    /// TOML that cannot be read — the profiles file — is a
    /// configuration that cannot be used.
    fn from(error: toml::de::Error) -> Self {
        Self::Config(error.to_string())
    }
}

impl From<toml::ser::Error> for CliError {
    /// TOML that cannot be written is a bug.
    fn from(error: toml::ser::Error) -> Self {
        Self::Internal(error.to_string())
    }
}

impl From<clap::Error> for CliError {
    /// An error of the parser is a wrong command line: its whole
    /// rendered message, usage included.
    fn from(error: clap::Error) -> Self {
        Self::Usage(error.render().to_string().trim_end().to_owned())
    }
}
