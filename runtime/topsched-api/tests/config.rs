//! The API's settings: defaults, the file, the environment and the
//! rules.

mod common;

use common::{entry, sha256_hex, tokens};
use topsched_api::config::{ApiConfig, AuthMode, ConfigError, Limits, TlsConfig, TokenEntry};
use topsched_api::topsched_engine::config::StoreBackend;
use topsched_api::topsched_engine::EngineConfig;
use topsched_api::Role;

fn refused(config: &ApiConfig) -> String {
    let ConfigError(why) = config.validate().expect_err("should be refused");
    why
}

fn var(name: &str, value: &str) -> (String, String) {
    (name.to_owned(), value.to_owned())
}

#[test]
fn the_defaults_are_the_documented_ones_and_valid() {
    let config = ApiConfig::default();
    assert_eq!(config.grpc_addr, "127.0.0.1:50051");
    assert_eq!(config.http_addr, "127.0.0.1:8080");
    assert_eq!(config.tls, None);
    assert_eq!(config.auth, AuthMode::None);
    assert!(config.reflection);
    assert_eq!(config.metrics_path, "/metrics");
    assert_eq!(config.engine, EngineConfig::default());
    assert_eq!(
        config.limits,
        Limits {
            max_request_bytes: 4_194_304,
            request_timeout_ms: 30_000,
            max_concurrent_requests: 1_024,
            stream_buffer: 1_024,
            default_page_size: 100,
            max_page_size: 1_000,
        }
    );
    config.validate().unwrap();
    assert!(config.grpc_socket_addr().unwrap().ip().is_loopback());
    assert_eq!(config.http_socket_addr().unwrap().port(), 8080);
}

#[test]
fn an_empty_file_is_the_defaults() {
    assert_eq!(ApiConfig::from_toml_str("").unwrap(), ApiConfig::default());
}

#[test]
fn a_full_file_is_read() {
    let hash = sha256_hex("s3cret");
    let text = format!(
        r#"
        grpc_addr = "0.0.0.0:7001"
        http_addr = "[::1]:7002"
        reflection = false
        metrics_path = "/internal/metrics"

        [tls]
        cert_path = "/etc/topsched/tls.crt"
        key_path = "/etc/topsched/tls.key"
        client_ca_path = "/etc/topsched/ca.crt"

        [auth]
        mode = "static_tokens"

        [[auth.tokens]]
        sha256_hex = "{hash}"
        subject = "ci"
        role = "user"
        tenants = ["acme", "globex"]

        [[auth.tokens]]
        sha256_hex = "{other}"
        subject = "ops"
        role = "admin"

        [limits]
        max_request_bytes = 1024
        request_timeout_ms = 5000
        max_concurrent_requests = 8
        stream_buffer = 16
        default_page_size = 10
        max_page_size = 50

        [engine]
        node_id = "scheduler-a"

        [engine.leader]
        ttl = 15000
        "#,
        other = sha256_hex("other"),
    );
    let config = ApiConfig::from_toml_str(&text).unwrap();
    assert_eq!(config.grpc_addr, "0.0.0.0:7001");
    assert_eq!(config.http_addr, "[::1]:7002");
    assert!(!config.reflection);
    assert_eq!(config.metrics_path, "/internal/metrics");
    assert_eq!(
        config.tls,
        Some(TlsConfig {
            cert_path: "/etc/topsched/tls.crt".into(),
            key_path: "/etc/topsched/tls.key".into(),
            client_ca_path: Some("/etc/topsched/ca.crt".into()),
        })
    );
    assert_eq!(
        config.auth,
        AuthMode::StaticTokens {
            tokens: vec![
                entry("s3cret", "ci", Role::User, &["acme", "globex"]),
                entry("other", "ops", Role::Admin, &[]),
            ]
        }
    );
    assert_eq!(
        config.limits,
        Limits {
            max_request_bytes: 1_024,
            request_timeout_ms: 5_000,
            max_concurrent_requests: 8,
            stream_buffer: 16,
            default_page_size: 10,
            max_page_size: 50,
        }
    );
    assert_eq!(config.engine.node_id, "scheduler-a");
    assert_eq!(config.engine.leader.ttl.as_millis(), 15_000);
    // What the file left out is the default.
    assert_eq!(config.engine.cycle, EngineConfig::default().cycle);
}

#[test]
fn a_configuration_survives_toml() {
    let config = ApiConfig {
        tls: Some(TlsConfig {
            cert_path: "c.pem".into(),
            key_path: "k.pem".into(),
            client_ca_path: None,
        }),
        auth: tokens(),
        ..ApiConfig::default()
    };
    let text = config.to_toml_string().unwrap();
    assert_eq!(ApiConfig::from_toml_str(&text).unwrap(), config);
    let plain = ApiConfig::default();
    let text = plain.to_toml_string().unwrap();
    assert_eq!(ApiConfig::from_toml_str(&text).unwrap(), plain);
}

#[test]
fn unknown_fields_are_refused_at_every_level() {
    let hash = sha256_hex("t");
    let cases = [
        "grpc_adr = \"127.0.0.1:1\"".to_owned(),
        "[limits]\nmax_page = 5".to_owned(),
        "[tls]\ncert_path = \"c\"\nkey_path = \"k\"\nca = \"x\"".to_owned(),
        // Tokens that would not be used: not ignored, refused.
        "[auth]\nmode = \"none\"\ntokens = []".to_owned(),
        format!(
            "[auth]\nmode = \"none\"\n[[auth.tokens]]\nsha256_hex = \"{hash}\"\n\
             subject = \"s\"\nrole = \"admin\""
        ),
        "[auth]\ntokens = []".to_owned(),
        "[auth]\nmode = \"static_tokens\"\ntoken = []".to_owned(),
        format!(
            "[auth]\nmode = \"static_tokens\"\n[[auth.tokens]]\nsha256_hex = \"{hash}\"\n\
             subject = \"s\"\nrole = \"user\"\ntenant = [\"acme\"]"
        ),
        "[engine]\nnode = \"a\"".to_owned(),
    ];
    for text in cases {
        assert!(ApiConfig::from_toml_str(&text).is_err(), "{text}");
    }
}

#[test]
fn values_of_the_wrong_kind_are_refused() {
    let hash = sha256_hex("t");
    let token = |role: &str, tenants: &str| {
        format!(
            "[auth]\nmode = \"static_tokens\"\n[[auth.tokens]]\nsha256_hex = \"{hash}\"\n\
             subject = \"s\"\nrole = \"{role}\"\ntenants = {tenants}"
        )
    };
    ApiConfig::from_toml_str(&token("viewer", "[\"acme\"]")).unwrap();
    for text in [
        token("root", "[]"),
        // Roles are spelt in lower case, and only so.
        token("Admin", "[]"),
        // A tenant's ID is held to the model's rules.
        token("user", "[\"Not A Tenant\"]"),
        "[auth]\nmode = \"oauth\"".to_owned(),
        "reflection = \"yes\"".to_owned(),
        "[limits]\nmax_page_size = -1".to_owned(),
        "[tls]\ncert_path = \"c\"".to_owned(),
    ] {
        assert!(ApiConfig::from_toml_str(&text).is_err(), "{text}");
    }
}

#[test]
fn addresses_must_parse() {
    type Set = fn(&mut ApiConfig, &str);
    let fields: [(&str, Set); 2] = [
        ("grpc_addr", |c, v| c.grpc_addr = v.to_owned()),
        ("http_addr", |c, v| c.http_addr = v.to_owned()),
    ];
    for (field, set) in fields {
        for good in ["0.0.0.0:0", "127.0.0.1:65535", "[::]:443"] {
            let mut config = ApiConfig::default();
            set(&mut config, good);
            config.validate().unwrap();
        }
        for bad in [
            "",
            "127.0.0.1",
            "localhost:80",
            "127.0.0.1:99999",
            "127.0.0.1:http",
            " 127.0.0.1:80",
            "::1:80:80",
        ] {
            let mut config = ApiConfig::default();
            set(&mut config, bad);
            let why = refused(&config);
            assert!(why.starts_with(&format!("{field}: ")), "{bad:?}: {why}");
        }
    }
}

#[test]
fn sizes_and_limits_must_be_above_zero() {
    type Zero = fn(&mut Limits);
    let cases: [(&str, Zero); 6] = [
        ("max_request_bytes", |l| l.max_request_bytes = 0),
        ("request_timeout_ms", |l| l.request_timeout_ms = 0),
        ("max_concurrent_requests", |l| l.max_concurrent_requests = 0),
        ("stream_buffer", |l| l.stream_buffer = 0),
        ("default_page_size", |l| l.default_page_size = 0),
        ("max_page_size", |l| l.max_page_size = 0),
    ];
    for (field, zero) in cases {
        let mut config = ApiConfig::default();
        zero(&mut config.limits);
        assert_eq!(
            refused(&config),
            format!("limits.{field}: must be above zero")
        );
    }
}

#[test]
fn the_default_page_is_at_most_the_largest() {
    let mut config = ApiConfig::default();
    config.limits.default_page_size = 50;
    config.limits.max_page_size = 50;
    config.validate().unwrap();
    config.limits.default_page_size = 51;
    assert_eq!(
        refused(&config),
        "limits.default_page_size: 51 is above limits.max_page_size, 50"
    );
}

fn with_tokens(tokens: Vec<TokenEntry>) -> ApiConfig {
    ApiConfig {
        auth: AuthMode::StaticTokens { tokens },
        ..ApiConfig::default()
    }
}

#[test]
fn a_hash_is_64_lower_case_hexadecimal_characters() {
    let good = sha256_hex("token");
    assert_eq!(good.len(), 64);
    with_tokens(vec![entry("token", "s", Role::User, &[])])
        .validate()
        .unwrap();

    let bad = [
        String::new(),
        good[..63].to_owned(),
        format!("{good}0"),
        good.to_uppercase(),
        format!("{}g", &good[..63]),
        format!("{} ", &good[..63]),
        format!("0x{}", &good[..62]),
        // The token where its hash belongs.
        "token".to_owned(),
        // 64 characters, not 64 bytes.
        "é".repeat(32),
        "é".repeat(64),
    ];
    for hash in bad {
        let mut token = entry("token", "s", Role::User, &[]);
        token.sha256_hex = hash.clone();
        // The second of two: the error names the one at fault.
        let config = with_tokens(vec![entry("first", "f", Role::Viewer, &[]), token]);
        let why = refused(&config);
        assert_eq!(
            why, "auth.tokens[1].sha256_hex: must be 64 lower-case hexadecimal characters",
            "{hash:?}"
        );
        // What was put there is not repeated: it may be a token.
        if hash.len() >= 32 {
            assert!(!why.contains(&hash));
        }
    }
}

#[test]
fn token_hashes_are_unique() {
    let config = with_tokens(vec![
        entry("one", "a", Role::Viewer, &[]),
        entry("two", "b", Role::User, &[]),
        // The same token under another name and role.
        entry("one", "c", Role::Admin, &[]),
    ]);
    assert_eq!(
        refused(&config),
        "auth.tokens[2].sha256_hex: the same hash as an earlier token"
    );
    // The same subject twice is two tokens of one person.
    with_tokens(vec![
        entry("one", "a", Role::Viewer, &[]),
        entry("two", "a", Role::Admin, &[]),
    ])
    .validate()
    .unwrap();
    // No tokens at all locks everybody out, and is allowed.
    with_tokens(Vec::new()).validate().unwrap();
}

#[test]
fn subjects_tls_paths_and_the_metrics_path_are_checked() {
    let mut token = entry("one", "a", Role::Viewer, &[]);
    token.subject = "  ".into();
    assert_eq!(
        refused(&with_tokens(vec![token])),
        "auth.tokens[0].subject: must not be empty"
    );

    let tls = TlsConfig {
        cert_path: "c.pem".into(),
        key_path: "k.pem".into(),
        client_ca_path: Some("ca.pem".into()),
    };
    type Blank = fn(&mut TlsConfig);
    let cases: [(&str, Blank); 3] = [
        ("cert_path", |t| t.cert_path = String::new()),
        ("key_path", |t| t.key_path = " ".into()),
        ("client_ca_path", |t| t.client_ca_path = Some(String::new())),
    ];
    for (field, blank) in cases {
        let mut tls = tls.clone();
        blank(&mut tls);
        let config = ApiConfig {
            tls: Some(tls),
            ..ApiConfig::default()
        };
        assert_eq!(refused(&config), format!("tls.{field}: must not be empty"));
    }
    ApiConfig {
        tls: Some(tls),
        ..ApiConfig::default()
    }
    .validate()
    .unwrap();

    let config = ApiConfig {
        metrics_path: "metrics".into(),
        ..ApiConfig::default()
    };
    assert_eq!(refused(&config), "metrics_path: must start with `/`");
}

#[test]
fn the_engines_section_is_held_to_the_engines_rules() {
    let mut config = ApiConfig::default();
    config.engine.node_id = "Not A Node".into();
    let why = refused(&config);
    assert!(why.starts_with("engine.node_id: "), "{why}");
    assert!(ApiConfig::from_toml_str("[engine]\nnode_id = \"\"").is_err());
    assert_eq!(
        ConfigError("x: y".into()).to_string(),
        "invalid configuration: x: y"
    );
}

#[test]
fn the_environment_overrides_the_file() {
    let mut config = ApiConfig::default();
    config
        .apply_env([
            var("TOPSCHED_API_GRPC_ADDR", "0.0.0.0:9000"),
            var("TOPSCHED_API_HTTP_ADDR", "0.0.0.0:9001"),
            var("TOPSCHED_API_REFLECTION", "false"),
            var("TOPSCHED_API_METRICS_PATH", "/m"),
            var("TOPSCHED_API_LIMITS__MAX_REQUEST_BYTES", "1"),
            var("TOPSCHED_API_LIMITS__REQUEST_TIMEOUT_MS", "2"),
            var("TOPSCHED_API_LIMITS__MAX_CONCURRENT_REQUESTS", "3"),
            var("TOPSCHED_API_LIMITS__STREAM_BUFFER", "4"),
            var("TOPSCHED_API_LIMITS__DEFAULT_PAGE_SIZE", "5"),
            var("TOPSCHED_API_LIMITS__MAX_PAGE_SIZE", "6"),
            // The engine's own variables reach its section.
            var("TOPSCHED_ENGINE_NODE_ID", "scheduler-b"),
            var("TOPSCHED_ENGINE_LEADER__TTL", "20000"),
            // Other variables are not looked at.
            var("PATH", "/bin"),
            var("TOPSCHED_GRPC_ADDR", "nonsense"),
        ])
        .unwrap();
    assert_eq!(config.grpc_addr, "0.0.0.0:9000");
    assert_eq!(config.http_addr, "0.0.0.0:9001");
    assert!(!config.reflection);
    assert_eq!(config.metrics_path, "/m");
    assert_eq!(
        config.limits,
        Limits {
            max_request_bytes: 1,
            request_timeout_ms: 2,
            max_concurrent_requests: 3,
            stream_buffer: 4,
            default_page_size: 5,
            max_page_size: 6,
        }
    );
    assert_eq!(config.engine.node_id, "scheduler-b");
    assert_eq!(config.engine.leader.ttl.as_millis(), 20_000);
    assert_eq!(config.engine.store, StoreBackend::Memory);
    config.validate().unwrap();
}

#[test]
fn a_bad_override_changes_nothing() {
    let cases = [
        vec![var("TOPSCHED_API_NO_SUCH_FIELD", "1")],
        vec![var("TOPSCHED_API_LIMITS__MAX_PAGE_SIZE", "many")],
        vec![var("TOPSCHED_API_REFLECTION", "yes")],
        // Tokens and TLS are for the file.
        vec![var("TOPSCHED_API_AUTH__MODE", "none")],
        vec![var("TOPSCHED_API_TLS__CERT_PATH", "c.pem")],
        // A good one beside a bad one of the engine's.
        vec![
            var("TOPSCHED_API_GRPC_ADDR", "0.0.0.0:9000"),
            var("TOPSCHED_ENGINE_NO_SUCH_FIELD", "1"),
        ],
        vec![
            var("TOPSCHED_ENGINE_NODE_ID", "scheduler-b"),
            var("TOPSCHED_API_LIMITS__STREAM_BUFFER", "-4"),
        ],
    ];
    for vars in cases {
        let mut config = ApiConfig::default();
        let ConfigError(why) = config.apply_env(vars.clone()).unwrap_err();
        assert!(
            vars.iter().any(|(name, _)| why.contains(name.as_str())),
            "{why}"
        );
        assert_eq!(config, ApiConfig::default(), "{vars:?}");
    }
}

#[test]
fn a_file_is_loaded_overridden_and_then_checked() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let path = dir.join("api-config-load.toml");
    // Not valid as it stands: the override puts it right.
    std::fs::write(
        &path,
        "[limits]\ndefault_page_size = 500\nmax_page_size = 200\n",
    )
    .unwrap();
    let ConfigError(why) = ApiConfig::load_with_env(&path, []).unwrap_err();
    assert!(why.starts_with("limits.default_page_size: "), "{why}");
    let config = ApiConfig::load_with_env(
        &path,
        [var("TOPSCHED_API_LIMITS__MAX_PAGE_SIZE", "500")],
    )
    .unwrap();
    assert_eq!(config.limits.default_page_size, 500);
    assert_eq!(config.limits.max_page_size, 500);

    // A file that cannot be read or parsed is named.
    let missing = dir.join("no-such-api-config.toml");
    let ConfigError(why) = ApiConfig::load_with_env(&missing, []).unwrap_err();
    assert!(why.contains("no-such-api-config.toml"), "{why}");
    std::fs::write(&path, "grpc_addr = 7").unwrap();
    let ConfigError(why) = ApiConfig::load_with_env(&path, []).unwrap_err();
    assert!(why.contains("api-config-load.toml"), "{why}");
    let _ = std::fs::remove_file(&path);
}
