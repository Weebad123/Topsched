//! The settings of the API.
//!
//! An [`ApiConfig`] is read from a TOML file, changed by environment
//! variables and then checked, the way the engine's own configuration
//! is, which it carries in its `engine` section:
//!
//! ```
//! use topsched_api::config::{ApiConfig, AuthMode};
//!
//! let mut config = ApiConfig::from_toml_str(
//!     r#"
//!     http_addr = "0.0.0.0:8080"
//!
//!     [auth]
//!     mode = "static_tokens"
//!
//!     [[auth.tokens]]
//!     sha256_hex = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
//!     subject = "ci"
//!     role = "user"
//!     tenants = ["acme"]
//!
//!     [engine]
//!     node_id = "scheduler-a"
//!     "#,
//! )
//! .unwrap();
//! assert_eq!(config.limits.default_page_size, 100); // a default
//! assert!(matches!(config.auth, AuthMode::StaticTokens { .. }));
//!
//! config
//!     .apply_env([
//!         ("TOPSCHED_API_LIMITS__MAX_PAGE_SIZE".to_string(), "500".to_string()),
//!         ("TOPSCHED_ENGINE_NODE_ID".to_string(), "scheduler-b".to_string()),
//!     ])
//!     .unwrap();
//! config.validate().unwrap();
//! assert_eq!(config.engine.node_id, "scheduler-b");
//! ```
//!
//! # File
//!
//! Every field has a default, so an empty file is a valid
//! configuration. A field the API does not know is an error.
//!
//! # Environment overrides
//!
//! A variable named [`ENV_PREFIX`] followed by the path of a field, in
//! upper case, with `__` between a section and its field, replaces
//! that field:
//!
//! | Variable | Field |
//! | --- | --- |
//! | `TOPSCHED_API_GRPC_ADDR` | `grpc_addr` |
//! | `TOPSCHED_API_HTTP_ADDR` | `http_addr` |
//! | `TOPSCHED_API_REFLECTION` | `reflection`: `true` or `false` |
//! | `TOPSCHED_API_METRICS_PATH` | `metrics_path` |
//! | `TOPSCHED_API_LIMITS__MAX_REQUEST_BYTES` | `limits.max_request_bytes` |
//! | `TOPSCHED_API_LIMITS__REQUEST_TIMEOUT_MS` | `limits.request_timeout_ms` |
//! | `TOPSCHED_API_LIMITS__MAX_CONCURRENT_REQUESTS` | `limits.max_concurrent_requests` |
//! | `TOPSCHED_API_LIMITS__STREAM_BUFFER` | `limits.stream_buffer` |
//! | `TOPSCHED_API_LIMITS__DEFAULT_PAGE_SIZE` | `limits.default_page_size` |
//! | `TOPSCHED_API_LIMITS__MAX_PAGE_SIZE` | `limits.max_page_size` |
//!
//! Variables that start with the engine's own prefix,
//! `TOPSCHED_ENGINE_`, are handed to the `engine` section, under the
//! engine's rules. TLS and tokens are set in the file only. A variable
//! with either prefix that names no field, or whose value does not
//! parse, is an error. Either all overrides apply or none does.
//!
//! # Validation
//!
//! [`ApiConfig::validate`] holds a configuration to these rules, and
//! names the field that breaks one:
//!
//! | Field | Rule |
//! | --- | --- |
//! | `grpc_addr`, `http_addr` | A socket address: an IP address and a port. |
//! | `tls.cert_path`, `tls.key_path`, `tls.client_ca_path` | Not empty. |
//! | `auth.tokens[i].sha256_hex` | 64 characters of `0`-`9` and `a`-`f`; no two tokens share one. |
//! | `auth.tokens[i].subject` | Not empty. |
//! | `limits.*` | Above zero. |
//! | `limits.default_page_size` | At most `limits.max_page_size`. |
//! | `metrics_path` | `/` and then letters, digits, `/`, `-`, `_` or `.`; not `/healthz`, `/readyz` or under `/v1`. |
//! | `engine` | The engine's own rules. |

use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use topsched_engine::{EngineConfig, EngineError};
use topsched_model::ids::TenantId;

use crate::auth::Role;

/// What the name of every environment override of the API starts with.
pub const ENV_PREFIX: &str = "TOPSCHED_API_";

/// How many characters the SHA-256 of a token has in hexadecimal.
pub const SHA256_HEX_LEN: usize = 64;

/// A configuration that cannot be used; names the field and says why.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("invalid configuration: {0}")]
pub struct ConfigError(pub String);

impl ConfigError {
    fn field(field: impl std::fmt::Display, why: impl std::fmt::Display) -> Self {
        Self(format!("{field}: {why}"))
    }
}

/// The engine's account of its own section, under that section's name.
fn engine_error(error: EngineError) -> ConfigError {
    match error {
        EngineError::Config(why) => ConfigError(format!("engine.{why}")),
        other => ConfigError(format!("engine: {other}")),
    }
}

/// The settings of the API. See the [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ApiConfig {
    /// Where the gRPC server listens. Default `127.0.0.1:50051`.
    pub grpc_addr: String,
    /// Where the HTTP server listens. Default `127.0.0.1:8080`.
    pub http_addr: String,
    /// The certificate both servers present; none serves plain text.
    pub tls: Option<TlsConfig>,
    /// Who may call.
    pub auth: AuthMode,
    /// The sizes and times requests are held to.
    pub limits: Limits,
    /// Whether the gRPC server answers reflection. Default `true`.
    pub reflection: bool,
    /// The HTTP path of the Prometheus metrics. Default `/metrics`.
    pub metrics_path: String,
    /// The settings of the engine the API fronts.
    pub engine: EngineConfig,
}

impl Default for ApiConfig {
    fn default() -> Self {
        Self {
            grpc_addr: "127.0.0.1:50051".into(),
            http_addr: "127.0.0.1:8080".into(),
            tls: None,
            auth: AuthMode::default(),
            limits: Limits::default(),
            reflection: true,
            metrics_path: "/metrics".into(),
            engine: EngineConfig::default(),
        }
    }
}

/// The certificate the servers present, and whose certificates they
/// ask of clients.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TlsConfig {
    /// The file of the certificate chain, in PEM.
    pub cert_path: String,
    /// The file of the private key, in PEM.
    pub key_path: String,
    /// The file of the authority client certificates must be signed
    /// by; none asks clients for no certificate.
    #[serde(default)]
    pub client_ca_path: Option<String>,
}

/// Who may call. In a file, the `mode` field says which.
///
/// Tokens beside `mode = "none"` are an error: tokens that are given
/// and not used would leave whoever wrote them believing the API is
/// closed.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawAuth", into = "RawAuth")]
pub enum AuthMode {
    /// Anybody, as an administrator. For development only.
    #[default]
    None,
    /// Whoever presents one of these bearer tokens.
    StaticTokens {
        /// The tokens. With none, nobody may call.
        tokens: Vec<TokenEntry>,
    },
}

/// [`AuthMode`] as a file spells it.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawAuth {
    mode: RawAuthMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tokens: Option<Vec<TokenEntry>>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RawAuthMode {
    None,
    StaticTokens,
}

impl TryFrom<RawAuth> for AuthMode {
    type Error = String;

    fn try_from(raw: RawAuth) -> Result<Self, String> {
        match (raw.mode, raw.tokens) {
            (RawAuthMode::None, None) => Ok(Self::None),
            (RawAuthMode::None, Some(_)) => Err(
                "tokens are given and mode is \"none\", which would not use them; \
                 set mode = \"static_tokens\""
                    .to_owned(),
            ),
            (RawAuthMode::StaticTokens, tokens) => Ok(Self::StaticTokens {
                tokens: tokens.unwrap_or_default(),
            }),
        }
    }
}

impl From<AuthMode> for RawAuth {
    fn from(mode: AuthMode) -> Self {
        match mode {
            AuthMode::None => Self {
                mode: RawAuthMode::None,
                tokens: None,
            },
            AuthMode::StaticTokens { tokens } => Self {
                mode: RawAuthMode::StaticTokens,
                tokens: Some(tokens),
            },
        }
    }
}

/// One bearer token: its hash, and who presents it.
///
/// The token itself is never configured, only its SHA-256.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenEntry {
    /// The SHA-256 of the token: 64 lower-case hexadecimal characters.
    pub sha256_hex: String,
    /// Who the token stands for, for logs.
    pub subject: String,
    /// What the token allows.
    pub role: Role,
    /// The tenants the token may write for. **Empty means every
    /// tenant.**
    #[serde(default)]
    pub tenants: Vec<TenantId>,
}

/// The sizes and times requests are held to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Limits {
    /// The largest request body, in bytes. Default 4 194 304: four
    /// mebibytes.
    pub max_request_bytes: usize,
    /// How long a request that is not a stream may take, in
    /// milliseconds. Default 30 000.
    pub request_timeout_ms: u64,
    /// How many requests are served at once. Default 1 024.
    pub max_concurrent_requests: usize,
    /// How many messages a stream holds for a slow reader before the
    /// reader is dropped. Default 1 024.
    pub stream_buffer: usize,
    /// The page of a list that asks for no size. Default 100.
    pub default_page_size: u32,
    /// The largest page of a list. Default 1 000.
    pub max_page_size: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_request_bytes: 4 * 1_024 * 1_024,
            request_timeout_ms: 30_000,
            max_concurrent_requests: 1_024,
            stream_buffer: 1_024,
            default_page_size: 100,
            max_page_size: 1_000,
        }
    }
}

fn is_sha256_hex(text: &str) -> bool {
    text.len() == SHA256_HEX_LEN && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn parsed<T: std::str::FromStr>(name: &str, value: &str) -> Result<T, ConfigError>
where
    T::Err: std::fmt::Display,
{
    value
        .parse()
        .map_err(|error| ConfigError(format!("{name}: {value:?}: {error}")))
}

impl ApiConfig {
    /// Reads a configuration from TOML and checks it.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] if the text is not TOML, has a field the API
    /// does not know or a value of the wrong type, or breaks a rule of
    /// [`validate`](Self::validate).
    pub fn from_toml_str(text: &str) -> Result<Self, ConfigError> {
        let config = Self::parse(text)?;
        config.validate()?;
        Ok(config)
    }

    /// Reads the configuration file at `path`, applies the overrides
    /// in the environment of the process and checks the result.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] if the file cannot be read, and as
    /// [`from_toml_str`](Self::from_toml_str) and
    /// [`apply_env`](Self::apply_env) do.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let vars = std::env::vars_os().filter_map(|(name, value)| {
            Some((name.into_string().ok()?, value.into_string().ok()?))
        });
        Self::load_with_env(path, vars)
    }

    /// [`load`](Self::load), with `vars` in the place of the
    /// environment of the process.
    ///
    /// # Errors
    ///
    /// As [`load`](Self::load).
    pub fn load_with_env(
        path: impl AsRef<Path>,
        vars: impl IntoIterator<Item = (String, String)>,
    ) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|error| ConfigError(format!("{}: {error}", path.display())))?;
        let mut config = Self::parse(&text)
            .map_err(|ConfigError(why)| ConfigError(format!("{}: {why}", path.display())))?;
        config.apply_env(vars)?;
        config.validate()?;
        Ok(config)
    }

    fn parse(text: &str) -> Result<Self, ConfigError> {
        toml::from_str(text).map_err(|error| ConfigError(error.to_string()))
    }

    /// Applies the environment overrides among `vars`, which are pairs
    /// of a variable's name and its value. See the
    /// [module documentation](self#environment-overrides) for the
    /// names. Variables of the engine's prefix go to the `engine`
    /// section.
    ///
    /// Of two variables with one name the later wins. The result is
    /// not checked: call [`validate`](Self::validate) afterwards.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] naming the variable, if one with either prefix
    /// names no field or its value does not parse. The configuration
    /// is then unchanged.
    pub fn apply_env(
        &mut self,
        vars: impl IntoIterator<Item = (String, String)>,
    ) -> Result<(), ConfigError> {
        // Sorted, so that the outcome does not depend on the order the
        // environment lists its variables in.
        let mut own = BTreeMap::new();
        let mut engine = Vec::new();
        for (name, value) in vars {
            if name.starts_with(ENV_PREFIX) {
                own.insert(name, value);
            } else if name.starts_with(topsched_engine::config::ENV_PREFIX) {
                engine.push((name, value));
            }
        }
        let mut next = self.clone();
        for (name, value) in &own {
            let limits = &mut next.limits;
            match &name[ENV_PREFIX.len()..] {
                "GRPC_ADDR" => next.grpc_addr = value.clone(),
                "HTTP_ADDR" => next.http_addr = value.clone(),
                "REFLECTION" => next.reflection = parsed(name, value)?,
                "METRICS_PATH" => next.metrics_path = value.clone(),
                "LIMITS__MAX_REQUEST_BYTES" => limits.max_request_bytes = parsed(name, value)?,
                "LIMITS__REQUEST_TIMEOUT_MS" => limits.request_timeout_ms = parsed(name, value)?,
                "LIMITS__MAX_CONCURRENT_REQUESTS" => {
                    limits.max_concurrent_requests = parsed(name, value)?;
                }
                "LIMITS__STREAM_BUFFER" => limits.stream_buffer = parsed(name, value)?,
                "LIMITS__DEFAULT_PAGE_SIZE" => limits.default_page_size = parsed(name, value)?,
                "LIMITS__MAX_PAGE_SIZE" => limits.max_page_size = parsed(name, value)?,
                _ => return Err(ConfigError(format!("{name}: names no field"))),
            }
        }
        next.engine.apply_env(engine).map_err(|error| match error {
            // The engine names the variable; nothing to add.
            EngineError::Config(why) => ConfigError(why),
            other => ConfigError(other.to_string()),
        })?;
        *self = next;
        Ok(())
    }

    /// Checks the configuration against the rules of the
    /// [module documentation](self#validation).
    ///
    /// # Errors
    ///
    /// [`ConfigError`] naming the first field that breaks a rule.
    pub fn validate(&self) -> Result<(), ConfigError> {
        for (field, addr) in [
            ("grpc_addr", &self.grpc_addr),
            ("http_addr", &self.http_addr),
        ] {
            addr.parse::<SocketAddr>().map_err(|error| {
                ConfigError::field(
                    field,
                    format_args!("{addr:?} is not a socket address: {error}"),
                )
            })?;
        }

        if let Some(tls) = &self.tls {
            let paths = [
                ("tls.cert_path", Some(&tls.cert_path)),
                ("tls.key_path", Some(&tls.key_path)),
                ("tls.client_ca_path", tls.client_ca_path.as_ref()),
            ];
            for (field, path) in paths {
                if path.is_some_and(|path| path.trim().is_empty()) {
                    return Err(ConfigError::field(field, "must not be empty"));
                }
            }
        }

        if let AuthMode::StaticTokens { tokens } = &self.auth {
            let mut seen = BTreeSet::new();
            for (index, token) in tokens.iter().enumerate() {
                let field = format!("auth.tokens[{index}]");
                // The hash is not echoed: a token pasted where its
                // hash belongs must not end up in a log.
                if !is_sha256_hex(&token.sha256_hex) {
                    return Err(ConfigError::field(
                        format_args!("{field}.sha256_hex"),
                        "must be 64 lower-case hexadecimal characters",
                    ));
                }
                if !seen.insert(token.sha256_hex.as_str()) {
                    return Err(ConfigError::field(
                        format_args!("{field}.sha256_hex"),
                        "the same hash as an earlier token",
                    ));
                }
                if token.subject.trim().is_empty() {
                    return Err(ConfigError::field(
                        format_args!("{field}.subject"),
                        "must not be empty",
                    ));
                }
            }
        }

        let limits = &self.limits;
        let sizes = [
            ("limits.max_request_bytes", limits.max_request_bytes as u128),
            (
                "limits.request_timeout_ms",
                u128::from(limits.request_timeout_ms),
            ),
            (
                "limits.max_concurrent_requests",
                limits.max_concurrent_requests as u128,
            ),
            ("limits.stream_buffer", limits.stream_buffer as u128),
            (
                "limits.default_page_size",
                u128::from(limits.default_page_size),
            ),
            ("limits.max_page_size", u128::from(limits.max_page_size)),
        ];
        for (field, value) in sizes {
            if value == 0 {
                return Err(ConfigError::field(field, "must be above zero"));
            }
        }
        if limits.default_page_size > limits.max_page_size {
            return Err(ConfigError::field(
                "limits.default_page_size",
                format_args!(
                    "{} is above limits.max_page_size, {}",
                    limits.default_page_size, limits.max_page_size
                ),
            ));
        }

        if !self.metrics_path.starts_with('/') {
            return Err(ConfigError::field("metrics_path", "must start with `/`"));
        }
        // The path is a route of the HTTP server, beside its own.
        if self.metrics_path.len() < 2
            || !self
                .metrics_path
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.'))
        {
            return Err(ConfigError::field(
                "metrics_path",
                "must be `/` and then letters, digits, `/`, `-`, `_` or `.`",
            ));
        }
        if matches!(self.metrics_path.as_str(), "/healthz" | "/readyz")
            || self.metrics_path == "/v1"
            || self.metrics_path.starts_with("/v1/")
        {
            return Err(ConfigError::field(
                "metrics_path",
                "is a path of the API itself: not `/healthz`, `/readyz` or under `/v1`",
            ));
        }

        self.engine.validate().map_err(engine_error)
    }

    /// The address the gRPC server listens on.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] if `grpc_addr` is not a socket address.
    pub fn grpc_socket_addr(&self) -> Result<SocketAddr, ConfigError> {
        parsed("grpc_addr", &self.grpc_addr)
    }

    /// The address the HTTP server listens on.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] if `http_addr` is not a socket address.
    pub fn http_socket_addr(&self) -> Result<SocketAddr, ConfigError> {
        parsed("http_addr", &self.http_addr)
    }

    /// The configuration as TOML.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] if it cannot be written as TOML.
    pub fn to_toml_string(&self) -> Result<String, ConfigError> {
        toml::to_string(self).map_err(|error| ConfigError(error.to_string()))
    }
}
