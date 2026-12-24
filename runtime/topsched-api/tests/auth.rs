//! Who is calling and what they may do: roles, tokens, the rules of
//! every operation, and the layer that stands in front of both
//! transports.

mod common;

use std::collections::BTreeSet;
use std::convert::Infallible;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use http::header::AUTHORIZATION;
use http::{Request, Response, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::{service_fn, Layer, ServiceExt};

use common::{
    bearer, entry, sha256_hex, tenant_id, tokens, ACME_USER_TOKEN, ADMIN_TOKEN, USER_TOKEN,
    VIEWER_TOKEN,
};
use topsched_api::auth::{ADMIN_SERVICE, SCHEDULER_SERVICE};
use topsched_api::config::AuthMode;
use topsched_api::topsched_proto::prost::Message;
use topsched_api::topsched_proto::tonic::{Code, Status};
use topsched_api::topsched_proto::v1;
use topsched_api::{
    authorize, ApiError, AuthLayer, Authenticator, Operation, Principal, RequestId, RequestIds,
    Role, Transport,
};

fn principal(role: Role, tenants: Option<&[&str]>) -> Principal {
    Principal {
        subject: "someone".into(),
        role,
        tenants: tenants.map(|names| names.iter().map(|name| tenant_id(name)).collect()),
    }
}

// ---------------------------------------------------------------------
// Roles
// ---------------------------------------------------------------------

#[test]
fn roles_are_ordered_viewer_user_admin() {
    assert!(Role::Viewer < Role::User);
    assert!(Role::User < Role::Admin);
    assert!(Role::Viewer < Role::Admin);
    assert_eq!(Role::ALL, [Role::Viewer, Role::User, Role::Admin]);
    let mut roles = vec![Role::Admin, Role::Viewer, Role::User];
    roles.sort();
    assert_eq!(roles, Role::ALL);
    assert_eq!(Role::ALL.into_iter().max(), Some(Role::Admin));
}

#[test]
fn roles_are_spelt_in_lower_case() {
    for (role, name) in [
        (Role::Viewer, "viewer"),
        (Role::User, "user"),
        (Role::Admin, "admin"),
    ] {
        assert_eq!(role.to_string(), name);
        assert_eq!(role.as_str(), name);
        assert_eq!(name.parse::<Role>().unwrap(), role);
        assert_eq!(serde_json::to_value(role).unwrap(), json!(name));
        assert_eq!(serde_json::from_value::<Role>(json!(name)).unwrap(), role);
    }
    for bad in ["Admin", "ADMIN", "root", "", " admin", "admin "] {
        assert!(bad.parse::<Role>().is_err(), "{bad:?}");
        assert!(
            serde_json::from_value::<Role>(json!(bad)).is_err(),
            "{bad:?}"
        );
    }
}

// ---------------------------------------------------------------------
// Authentication
// ---------------------------------------------------------------------

#[test]
fn a_configured_token_is_its_principal() {
    let auth = Authenticator::from_config(&tokens());
    assert!(!auth.is_open());
    let cases = [
        (VIEWER_TOKEN, "vera", Role::Viewer, None),
        (USER_TOKEN, "uma", Role::User, None),
        (ACME_USER_TOKEN, "ula", Role::User, Some(&["acme"][..])),
        (ADMIN_TOKEN, "ada", Role::Admin, None),
    ];
    for (token, subject, role, tenants) in cases {
        let who = auth.authenticate(Some(&bearer(token))).unwrap();
        assert_eq!(
            who,
            Principal {
                subject: subject.into(),
                ..principal(role, tenants)
            }
        );
    }
}

#[test]
fn the_scheme_is_bearer_in_any_case() {
    let auth = Authenticator::from_config(&tokens());
    for header in [
        format!("Bearer {ADMIN_TOKEN}"),
        format!("bearer {ADMIN_TOKEN}"),
        format!("BEARER {ADMIN_TOKEN}"),
        format!("Bearer   {ADMIN_TOKEN}"),
        format!("  Bearer {ADMIN_TOKEN}  "),
    ] {
        let who = auth.authenticate(Some(&header)).unwrap();
        assert_eq!(who.role, Role::Admin, "{header:?}");
    }
}

#[test]
fn anything_else_is_unauthenticated() {
    let auth = Authenticator::from_config(&tokens());
    assert_eq!(auth.authenticate(None), Err(ApiError::Unauthenticated));
    let hash = sha256_hex(ADMIN_TOKEN);
    let bad = [
        String::new(),
        " ".to_owned(),
        "Bearer".to_owned(),
        "Bearer ".to_owned(),
        "Bearer    ".to_owned(),
        // The token alone, or under another scheme.
        ADMIN_TOKEN.to_owned(),
        format!("Basic {ADMIN_TOKEN}"),
        format!("Token {ADMIN_TOKEN}"),
        format!("Bearer{ADMIN_TOKEN}"),
        format!("Bearer\t{ADMIN_TOKEN}"),
        format!("Bearer: {ADMIN_TOKEN}"),
        // Nearly the token.
        format!("Bearer {}", &ADMIN_TOKEN[..ADMIN_TOKEN.len() - 1]),
        format!("Bearer {ADMIN_TOKEN}x"),
        format!("Bearer {}", ADMIN_TOKEN.to_uppercase()),
        format!("Bearer {ADMIN_TOKEN} extra"),
        format!("Bearer {ADMIN_TOKEN},{VIEWER_TOKEN}"),
        format!("Bearer {VIEWER_TOKEN} {ADMIN_TOKEN}"),
        format!("Bearer \"{ADMIN_TOKEN}\""),
        format!("Bearer {ADMIN_TOKEN}\n"),
        format!("Bearer {ADMIN_TOKEN}\0"),
        // The hash is not the token: reading the configuration does
        // not let anybody in.
        format!("Bearer {hash}"),
        format!("Bearer {}", hash.to_uppercase()),
        "Bearer unknown".to_owned(),
        "Bearer admin".to_owned(),
        "Bearer ada".to_owned(),
    ];
    for header in bad {
        assert_eq!(
            auth.authenticate(Some(&header)),
            Err(ApiError::Unauthenticated),
            "{header:?}"
        );
    }
}

#[test]
fn with_no_tokens_nobody_is_let_in() {
    let auth = Authenticator::from_config(&AuthMode::StaticTokens { tokens: Vec::new() });
    assert!(!auth.is_open());
    for header in [None, Some(""), Some("Bearer "), Some("Bearer anything")] {
        assert_eq!(auth.authenticate(header), Err(ApiError::Unauthenticated));
    }
}

#[test]
fn a_token_whose_hash_is_malformed_lets_nobody_in() {
    let mut broken = entry("broken", "b", Role::Admin, &[]);
    broken.sha256_hex = "zz".repeat(32);
    let mut short = entry("short", "s", Role::Admin, &[]);
    short.sha256_hex = String::new();
    let auth = Authenticator::from_config(&AuthMode::StaticTokens {
        tokens: vec![broken, short, entry("good", "g", Role::Viewer, &[])],
    });
    for token in ["broken", "short", "", &"zz".repeat(32)] {
        assert_eq!(
            auth.authenticate(Some(&bearer(token))),
            Err(ApiError::Unauthenticated)
        );
    }
    // The ones beside it still work, and as themselves.
    let good = auth.authenticate(Some(&bearer("good"))).unwrap();
    assert_eq!((good.subject.as_str(), good.role), ("g", Role::Viewer));
}

#[test]
fn every_token_is_told_from_every_other() {
    // Many tokens, alike but for a character: each is itself alone.
    let names: Vec<String> = (0..50).map(|n| format!("token-{n:02}")).collect();
    let auth = Authenticator::from_config(&AuthMode::StaticTokens {
        tokens: names
            .iter()
            .enumerate()
            .map(|(n, name)| entry(name, &format!("subject-{n}"), Role::ALL[n % 3], &[]))
            .collect(),
    });
    for (n, name) in names.iter().enumerate() {
        let who = auth.authenticate(Some(&bearer(name))).unwrap();
        assert_eq!(who.subject, format!("subject-{n}"));
        assert_eq!(who.role, Role::ALL[n % 3]);
    }
    assert!(auth.authenticate(Some(&bearer("token-50"))).is_err());
}

#[test]
fn an_empty_tenant_list_is_every_tenant_and_a_list_is_that_list() {
    let auth = Authenticator::from_config(&AuthMode::StaticTokens {
        tokens: vec![
            entry("all", "a", Role::User, &[]),
            entry("two", "t", Role::User, &["globex", "acme", "acme"]),
        ],
    });
    let all = auth.authenticate(Some(&bearer("all"))).unwrap();
    assert_eq!(all.tenants, None);
    assert!(all.may_act_for(&tenant_id("anyone")));
    let two = auth.authenticate(Some(&bearer("two"))).unwrap();
    assert_eq!(
        two.tenants,
        Some(BTreeSet::from([tenant_id("acme"), tenant_id("globex")]))
    );
    assert!(two.may_act_for(&tenant_id("acme")));
    assert!(!two.may_act_for(&tenant_id("initech")));
}

#[test]
fn without_authentication_everybody_is_an_anonymous_administrator() {
    let auth = Authenticator::from_config(&AuthMode::None);
    assert!(auth.is_open());
    for header in [None, Some(""), Some("Bearer whatever"), Some("garbage")] {
        let who = auth.authenticate(header).unwrap();
        assert_eq!(who, Principal::anonymous_admin());
        assert_eq!(who.subject, "anonymous");
        assert_eq!(who.role, Role::Admin);
        assert_eq!(who.tenants, None);
    }
}

#[test]
fn an_authenticator_does_not_show_its_tokens() {
    let auth = Authenticator::from_config(&tokens());
    let shown = format!("{auth:?}");
    assert_eq!(shown, "Authenticator(4 tokens)");
    assert!(!shown.contains(&sha256_hex(ADMIN_TOKEN)));
    assert_eq!(
        format!("{:?}", Authenticator::from_config(&AuthMode::None)),
        "Authenticator(none)"
    );
}

// ---------------------------------------------------------------------
// Operations
// ---------------------------------------------------------------------

const SCHEDULER_WRITES: [Operation; 3] = [
    Operation::SubmitWorkload,
    Operation::WithdrawWorkload,
    Operation::ResizeWorkload,
];

const SCHEDULER_READS: [Operation; 8] = [
    Operation::GetWorkload,
    Operation::ListWorkloads,
    Operation::PreviewPlacement,
    Operation::Explain,
    Operation::GetQueueStatus,
    Operation::GetClusterStatus,
    Operation::WatchNotices,
    Operation::WatchDecisions,
];

const ADMIN_OPERATIONS: [Operation; 13] = [
    Operation::Bootstrap,
    Operation::GetTopology,
    Operation::GetTopologySpec,
    Operation::GetDomain,
    Operation::ListAllocations,
    Operation::ListReservations,
    Operation::PushSignal,
    Operation::SetHealth,
    Operation::InjectFault,
    Operation::TriggerCycle,
    Operation::GetPolicy,
    Operation::SetPolicy,
    Operation::GetMetrics,
];

/// The role an operation needs, written down here a second time, by
/// hand: the rules, not the code's account of them.
fn needs(operation: Operation) -> Option<Role> {
    if operation == Operation::Health {
        None
    } else if ADMIN_OPERATIONS.contains(&operation) {
        Some(Role::Admin)
    } else if SCHEDULER_WRITES.contains(&operation) {
        Some(Role::User)
    } else {
        assert!(SCHEDULER_READS.contains(&operation) || operation == Operation::Metrics);
        Some(Role::Viewer)
    }
}

/// The RPCs of the service in `file`, as the schema lists them.
fn rpcs_of(file: &str) -> Vec<String> {
    let path = format!(
        "{}/../topsched-proto/proto/topsched/v1/{file}",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{path}: {error}"))
        .lines()
        .filter_map(|line| line.trim().strip_prefix("rpc "))
        .map(|rest| rest.split('(').next().unwrap().trim().to_owned())
        .collect()
}

#[test]
fn there_is_one_operation_for_every_rpc_and_two_more() {
    let all: BTreeSet<Operation> = Operation::ALL.into_iter().collect();
    assert_eq!(all.len(), Operation::ALL.len(), "an operation twice");
    assert_eq!(all.len(), 26);

    for (service, file, count) in [
        (SCHEDULER_SERVICE, "scheduler.proto", 11),
        (ADMIN_SERVICE, "admin.proto", 13),
    ] {
        let schema = rpcs_of(file);
        assert_eq!(schema.len(), count, "{schema:?}");
        let ours: Vec<&str> = Operation::ALL
            .into_iter()
            .filter_map(Operation::rpc)
            .filter(|(of, _)| *of == service)
            .map(|(_, rpc)| rpc)
            .collect();
        // Each once, and in the schema's order.
        assert_eq!(ours, schema, "{service}");
    }
    // The name of each is the name of its RPC.
    for operation in Operation::ALL {
        if let Some((_, rpc)) = operation.rpc() {
            assert_eq!(format!("{operation:?}"), rpc);
        }
    }
    let http_only: Vec<Operation> = Operation::ALL
        .into_iter()
        .filter(|operation| operation.rpc().is_none())
        .collect();
    assert_eq!(http_only, [Operation::Metrics, Operation::Health]);
}

#[test]
fn the_lists_of_this_test_cover_every_operation() {
    let mut listed: Vec<Operation> = SCHEDULER_WRITES
        .into_iter()
        .chain(SCHEDULER_READS)
        .chain(ADMIN_OPERATIONS)
        .chain([Operation::Metrics, Operation::Health])
        .collect();
    listed.sort();
    let mut all = Operation::ALL.to_vec();
    all.sort();
    assert_eq!(listed, all);
}

#[test]
fn every_operation_needs_the_role_the_rules_give_it() {
    for operation in Operation::ALL {
        assert_eq!(operation.required_role(), needs(operation), "{operation:?}");
        assert_eq!(
            operation.is_admin(),
            ADMIN_OPERATIONS.contains(&operation),
            "{operation:?}"
        );
        assert_eq!(
            operation.is_tenant_scoped(),
            SCHEDULER_WRITES.contains(&operation),
            "{operation:?}"
        );
    }
    // The metrics over HTTP are a viewer's; the RPC is an admin's.
    assert_eq!(Operation::Metrics.required_role(), Some(Role::Viewer));
    assert_eq!(Operation::GetMetrics.required_role(), Some(Role::Admin));
    assert_eq!(Operation::Health.required_role(), None);
}

// ---------------------------------------------------------------------
// Authorization
// ---------------------------------------------------------------------

#[test]
fn the_whole_matrix_of_roles_and_operations() {
    let acme = tenant_id("acme");
    let mut allowed = 0;
    let mut denied = 0;
    for operation in Operation::ALL {
        for role in Role::ALL {
            // Held to no list of tenants, the role alone decides.
            let who = principal(role, None);
            for tenant in [None, Some(&acme)] {
                let result = authorize(&who, operation, tenant);
                let expected = match needs(operation) {
                    Some(required) if role < required => {
                        Err(ApiError::PermissionDenied { required })
                    }
                    _ => Ok(()),
                };
                assert_eq!(result, expected, "{role} {operation:?} {tenant:?}");
                if result.is_ok() {
                    allowed += 1;
                } else {
                    denied += 1;
                }
            }
        }
    }
    // Counted by hand: an admin may do all 26; a user may not do the 13
    // admin operations; a viewer may do neither those nor the 3 writes.
    assert_eq!(allowed, 2 * (26 + 13 + 10));
    assert_eq!(denied, 2 * (13 + 16));
}

#[test]
fn a_viewer_reads_and_nothing_more() {
    let viewer = principal(Role::Viewer, None);
    for operation in SCHEDULER_READS
        .into_iter()
        .chain([Operation::Metrics, Operation::Health])
    {
        assert_eq!(authorize(&viewer, operation, None), Ok(()), "{operation:?}");
    }
    for operation in SCHEDULER_WRITES {
        assert_eq!(
            authorize(&viewer, operation, Some(&tenant_id("acme"))),
            Err(ApiError::PermissionDenied {
                required: Role::User
            }),
            "{operation:?}"
        );
    }
    for operation in ADMIN_OPERATIONS {
        assert_eq!(
            authorize(&viewer, operation, None),
            Err(ApiError::PermissionDenied {
                required: Role::Admin
            }),
            "{operation:?}"
        );
    }
}

#[test]
fn a_user_writes_workloads_and_administers_nothing() {
    let user = principal(Role::User, None);
    for operation in SCHEDULER_WRITES.into_iter().chain(SCHEDULER_READS) {
        assert_eq!(
            authorize(&user, operation, Some(&tenant_id("acme"))),
            Ok(()),
            "{operation:?}"
        );
    }
    // Not even the admin operations that only read.
    for operation in ADMIN_OPERATIONS {
        for tenant in [None, Some(&tenant_id("acme"))] {
            assert_eq!(
                authorize(&user, operation, tenant),
                Err(ApiError::PermissionDenied {
                    required: Role::Admin
                }),
                "{operation:?}"
            );
        }
    }
}

#[test]
fn an_admin_may_do_everything() {
    let admin = principal(Role::Admin, None);
    for operation in Operation::ALL {
        for tenant in [None, Some(&tenant_id("acme"))] {
            assert_eq!(
                authorize(&admin, operation, tenant),
                Ok(()),
                "{operation:?}"
            );
        }
    }
}

#[test]
fn a_principal_held_to_tenants_writes_for_those_alone() {
    let (acme, globex, initech) = (tenant_id("acme"), tenant_id("globex"), tenant_id("initech"));
    let denied = Err(ApiError::PermissionDenied {
        required: Role::User,
    });
    for role in [Role::User, Role::Admin] {
        let who = principal(role, Some(&["acme", "globex"]));
        for operation in SCHEDULER_WRITES {
            assert_eq!(authorize(&who, operation, Some(&acme)), Ok(()));
            assert_eq!(authorize(&who, operation, Some(&globex)), Ok(()));
            // Another tenant's workloads are not theirs to touch,
            // whatever the role.
            assert_eq!(authorize(&who, operation, Some(&initech)), denied, "{role}");
            // Nor is a write that does not say for whom.
            assert_eq!(authorize(&who, operation, None), denied, "{role}");
        }
    }
}

#[test]
fn tenant_names_are_matched_exactly() {
    let who = principal(Role::User, Some(&["acme"]));
    for near in ["acme2", "acm", "xacme", "acme-eu", "a"] {
        assert!(
            authorize(&who, Operation::SubmitWorkload, Some(&tenant_id(near))).is_err(),
            "{near}"
        );
    }
}

#[test]
fn a_principal_held_to_no_tenant_at_all_writes_for_nobody() {
    let who = principal(Role::Admin, Some(&[]));
    for operation in SCHEDULER_WRITES {
        for tenant in [None, Some(&tenant_id("acme"))] {
            assert!(authorize(&who, operation, tenant).is_err(), "{operation:?}");
        }
    }
    // What is not a tenant's write is as the role has it.
    assert_eq!(authorize(&who, Operation::SetPolicy, None), Ok(()));
    assert_eq!(authorize(&who, Operation::GetWorkload, None), Ok(()));
}

#[test]
fn a_tenant_list_never_adds_anything() {
    let acme = tenant_id("acme");
    // A viewer of acme is still a viewer; a user of acme still no
    // admin.
    let viewer = principal(Role::Viewer, Some(&["acme"]));
    for operation in SCHEDULER_WRITES {
        assert_eq!(
            authorize(&viewer, operation, Some(&acme)),
            Err(ApiError::PermissionDenied {
                required: Role::User
            })
        );
    }
    let user = principal(Role::User, Some(&["acme"]));
    for operation in ADMIN_OPERATIONS {
        assert_eq!(
            authorize(&user, operation, Some(&acme)),
            Err(ApiError::PermissionDenied {
                required: Role::Admin
            })
        );
    }
    // And takes nothing from what is not a tenant's write: reads are
    // the role's, with or without a tenant named.
    for operation in SCHEDULER_READS.into_iter().chain([Operation::Metrics]) {
        for tenant in [None, Some(&acme), Some(&tenant_id("initech"))] {
            assert_eq!(
                authorize(&viewer, operation, tenant),
                Ok(()),
                "{operation:?}"
            );
            assert_eq!(authorize(&user, operation, tenant), Ok(()), "{operation:?}");
        }
    }
}

#[test]
fn health_needs_nothing() {
    for role in Role::ALL {
        for tenants in [None, Some(&[][..]), Some(&["acme"][..])] {
            let who = principal(role, tenants);
            assert_eq!(authorize(&who, Operation::Health, None), Ok(()));
        }
    }
}

#[test]
fn a_denial_is_a_403_and_not_a_401() {
    let viewer = principal(Role::Viewer, None);
    let error = authorize(&viewer, Operation::SetPolicy, None).unwrap_err();
    assert_eq!(error.to_status().code(), Code::PermissionDenied);
    assert_eq!(error.http_status(), StatusCode::FORBIDDEN);
    assert_eq!(error.code_name(), "PERMISSION_DENIED");
}

#[test]
fn tokens_end_to_end_from_the_header_to_the_verdict() {
    let auth = Authenticator::from_config(&tokens());
    let acme = tenant_id("acme");
    let globex = tenant_id("globex");
    let verdict = |token: &str, operation, tenant| {
        let who = auth.authenticate(Some(&bearer(token)))?;
        authorize(&who, operation, tenant)
    };
    let user = Err(ApiError::PermissionDenied {
        required: Role::User,
    });
    let admin = Err(ApiError::PermissionDenied {
        required: Role::Admin,
    });

    assert_eq!(
        verdict(VIEWER_TOKEN, Operation::ListWorkloads, None),
        Ok(())
    );
    assert_eq!(
        verdict(VIEWER_TOKEN, Operation::SubmitWorkload, Some(&acme)),
        user
    );
    assert_eq!(verdict(VIEWER_TOKEN, Operation::TriggerCycle, None), admin);

    assert_eq!(
        verdict(USER_TOKEN, Operation::SubmitWorkload, Some(&acme)),
        Ok(())
    );
    assert_eq!(
        verdict(USER_TOKEN, Operation::SubmitWorkload, Some(&globex)),
        Ok(())
    );
    assert_eq!(verdict(USER_TOKEN, Operation::InjectFault, None), admin);

    assert_eq!(
        verdict(ACME_USER_TOKEN, Operation::ResizeWorkload, Some(&acme)),
        Ok(())
    );
    assert_eq!(
        verdict(ACME_USER_TOKEN, Operation::ResizeWorkload, Some(&globex)),
        user
    );
    assert_eq!(
        verdict(ACME_USER_TOKEN, Operation::WithdrawWorkload, None),
        user
    );
    assert_eq!(
        verdict(ACME_USER_TOKEN, Operation::GetClusterStatus, None),
        Ok(())
    );
    assert_eq!(
        verdict(ACME_USER_TOKEN, Operation::SetHealth, Some(&acme)),
        admin
    );

    assert_eq!(verdict(ADMIN_TOKEN, Operation::SetPolicy, None), Ok(()));
    assert_eq!(
        verdict(ADMIN_TOKEN, Operation::SubmitWorkload, Some(&globex)),
        Ok(())
    );

    // No token: not a matter of roles at all.
    assert_eq!(
        verdict("nobody", Operation::Health, None),
        Err(ApiError::Unauthenticated)
    );
}

// ---------------------------------------------------------------------
// The layer
// ---------------------------------------------------------------------

/// What the service behind the layer saw of each request it was given.
type Seen = Arc<Mutex<Vec<(Option<Principal>, Option<RequestId>)>>>;

fn layer(mode: &AuthMode, transport: Transport) -> AuthLayer {
    AuthLayer::new(
        Authenticator::from_config(mode),
        RequestIds::new("node-a"),
        transport,
    )
}

/// Sends `request` through `layer` to a service that answers 200
/// `inside`, and returns the response and what that service saw.
async fn send(layer: &AuthLayer, request: Request<Body>) -> (Response<Body>, Seen) {
    let seen = Seen::default();
    let record = seen.clone();
    let inner = service_fn(move |request: Request<Body>| {
        let record = record.clone();
        async move {
            record.lock().unwrap().push((
                request.extensions().get::<Principal>().cloned(),
                request.extensions().get::<RequestId>().cloned(),
            ));
            Ok::<_, Infallible>(Response::new(Body::from("inside")))
        }
    });
    let response = layer.layer(inner).oneshot(request).await.unwrap();
    (response, seen)
}

fn request(path: &str, authorization: &[&str]) -> Request<Body> {
    let mut builder = Request::builder().uri(path);
    for value in authorization {
        builder = builder.header(AUTHORIZATION, *value);
    }
    builder.body(Body::empty()).unwrap()
}

async fn text_of(response: Response<Body>) -> String {
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[tokio::test]
async fn a_request_with_a_good_token_goes_on_with_its_principal() {
    for transport in [Transport::Rest, Transport::Grpc] {
        let layer = layer(&tokens(), transport);
        let (response, seen) = send(
            &layer,
            request("/v1/workloads", &[&bearer(ACME_USER_TOKEN)]),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(text_of(response).await, "inside");
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        let (who, id) = &seen[0];
        assert_eq!(
            who.as_ref().unwrap(),
            &Principal {
                subject: "ula".into(),
                ..principal(Role::User, Some(&["acme"]))
            }
        );
        assert_eq!(id.as_ref().unwrap().as_str(), "node-a-1");
    }
}

#[tokio::test]
async fn rest_refuses_a_missing_or_bad_token_with_a_401_and_the_error_body() {
    let layer = layer(&tokens(), Transport::Rest);
    let hash = sha256_hex(ADMIN_TOKEN);
    let attempts: Vec<Vec<String>> = vec![
        vec![],
        vec![String::new()],
        vec!["Bearer".into()],
        vec!["Bearer wrong".into()],
        vec![ADMIN_TOKEN.into()],
        vec![format!("Basic {ADMIN_TOKEN}")],
        vec![format!("Bearer {hash}")],
        vec![format!("Bearer {ADMIN_TOKEN}x")],
        // Two headers, even two good ones, are no credentials.
        vec![bearer(ADMIN_TOKEN), bearer(ADMIN_TOKEN)],
        vec![bearer("wrong"), bearer(ADMIN_TOKEN)],
        vec![bearer(ADMIN_TOKEN), bearer("wrong")],
    ];
    for (n, attempt) in attempts.iter().enumerate() {
        let headers: Vec<&str> = attempt.iter().map(String::as_str).collect();
        let (response, seen) = send(&layer, request("/v1/policy", &headers)).await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "{attempt:?}");
        assert_eq!(response.headers()["www-authenticate"], "Bearer");
        assert_eq!(response.headers()["content-type"], "application/json");
        let id = format!("node-a-{}", n + 1);
        assert_eq!(response.headers()["x-request-id"], id.as_str());
        let body: Value = serde_json::from_str(&text_of(response).await).unwrap();
        assert_eq!(
            body,
            json!({
                "code": "UNAUTHENTICATED",
                "message": "authentication required",
                "request_id": id,
            }),
            "{attempt:?}"
        );
        // The service inside never saw the request.
        assert!(seen.lock().unwrap().is_empty(), "{attempt:?}");
    }
}

#[tokio::test]
async fn a_token_that_is_not_text_is_refused() {
    let layer = layer(&tokens(), Transport::Rest);
    let mut request = request("/v1/policy", &[]);
    request.headers_mut().insert(
        AUTHORIZATION,
        http::HeaderValue::from_bytes(b"Bearer \xff\xfe").unwrap(),
    );
    let (response, seen) = send(&layer, request).await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert!(seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn grpc_refuses_a_missing_or_bad_token_with_an_unauthenticated_status() {
    let layer = layer(&tokens(), Transport::Grpc);
    let attempts = [vec![], vec!["Bearer wrong"], vec!["Basic abc"]];
    for (n, headers) in attempts.into_iter().enumerate() {
        let path = "/topsched.v1.AdminService/SetPolicy";
        let (response, seen) = send(&layer, request(path, &headers)).await;
        // gRPC: the HTTP status is 200, and the status is in the
        // headers.
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["content-type"], "application/grpc");
        assert_eq!(response.headers()["grpc-status"], "16");
        // Each attempt is a request, counted.
        let id = format!("node-a-{}", n + 1);
        assert_eq!(response.headers()["x-request-id"], id.as_str());
        let status = Status::from_header_map(response.headers()).unwrap();
        assert_eq!(status.code(), Code::Unauthenticated);
        assert_eq!(status.message(), "authentication required");
        let detail = v1::ErrorDetail::decode(status.details()).unwrap();
        assert_eq!(detail, ApiError::Unauthenticated.to_detail());
        assert_eq!(detail.message, "authentication required");
        assert_eq!(text_of(response).await, "");
        assert!(seen.lock().unwrap().is_empty(), "{headers:?}");
    }
}

#[tokio::test]
async fn a_refusal_does_not_say_what_was_wrong_with_the_token() {
    let layer = layer(&tokens(), Transport::Rest);
    let mut bodies = BTreeSet::new();
    for headers in [
        vec![],
        vec!["Bearer wrong"],
        vec!["Basic abc"],
        vec!["Bearer"],
    ] {
        let (response, _) = send(&layer, request("/v1/policy", &headers)).await;
        let mut body: Value = serde_json::from_str(&text_of(response).await).unwrap();
        body.as_object_mut().unwrap().remove("request_id");
        bodies.insert(body.to_string());
    }
    assert_eq!(bodies.len(), 1, "{bodies:?}");
}

#[tokio::test]
async fn every_path_is_authenticated_unless_it_is_let_through_by_name() {
    let strict = layer(&tokens(), Transport::Rest);
    for path in [
        "/",
        "/healthz",
        "/metrics",
        "/v1/workloads",
        "/anything/else",
    ] {
        let (response, seen) = send(&strict, request(path, &[])).await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "{path}");
        assert!(seen.lock().unwrap().is_empty());
    }

    let open = strict.clone().allow_anonymous("/healthz");
    // Without a token, and with a bad one: through, as nobody.
    for headers in [vec![], vec!["Bearer wrong"]] {
        let (response, seen) = send(&open, request("/healthz", &headers)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].0, None, "no principal is made up");
        assert!(seen[0].1.is_some(), "the request still has an ID");
    }
    // With a good one: as whoever it is.
    let (_, seen) = send(
        &open,
        request("/healthz?verbose=1", &[&bearer(VIEWER_TOKEN)]),
    )
    .await;
    assert_eq!(
        seen.lock().unwrap()[0].0.as_ref().unwrap().role,
        Role::Viewer
    );

    // Only that path, exactly; everything else is as before.
    for path in [
        "/healthz/",
        "/healthz/../v1/policy",
        "/healthzz",
        "/v1/healthz",
        "//healthz",
        "/HEALTHZ",
        "/healthz%2f..%2fv1%2fpolicy",
        "/v1/policy?path=/healthz",
        "/metrics",
    ] {
        let (response, seen) = send(&open, request(path, &[])).await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "{path}");
        assert!(seen.lock().unwrap().is_empty(), "{path}");
    }
    // The layer it was made from is not changed.
    let (response, _) = send(&strict, request("/healthz", &[])).await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn a_principal_cannot_be_brought_in_from_outside_the_layer() {
    let layer = layer(&tokens(), Transport::Rest).allow_anonymous("/healthz");
    let forged = Principal {
        subject: "mallory".into(),
        ..principal(Role::Admin, None)
    };

    // On a path that needs a token: refused all the same.
    let mut bad = request("/v1/policy", &[]);
    bad.extensions_mut().insert(forged.clone());
    let (response, seen) = send(&layer, bad).await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert!(seen.lock().unwrap().is_empty());

    // On an open path: through, and as nobody.
    let mut open = request("/healthz", &[]);
    open.extensions_mut().insert(forged.clone());
    let (_, seen) = send(&layer, open).await;
    assert_eq!(seen.lock().unwrap()[0].0, None);

    // With a real token: as the token's principal, not the forged one.
    let mut real = request("/v1/policy", &[&bearer(VIEWER_TOKEN)]);
    real.extensions_mut().insert(forged);
    let (_, seen) = send(&layer, real).await;
    let who = seen.lock().unwrap()[0].0.clone().unwrap();
    assert_eq!((who.subject.as_str(), who.role), ("vera", Role::Viewer));
}

#[tokio::test]
async fn headers_that_only_look_like_credentials_are_not() {
    let layer = layer(&tokens(), Transport::Rest);
    let good = bearer(ADMIN_TOKEN);
    for name in [
        "x-authorization",
        "proxy-authorization",
        "x-forwarded-authorization",
        "x-principal",
        "x-role",
        "cookie",
    ] {
        let request = Request::builder()
            .uri("/v1/policy")
            .header(name, good.as_str())
            .header("x-role", "admin")
            .body(Body::empty())
            .unwrap();
        let (response, seen) = send(&layer, request).await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "{name}");
        assert!(seen.lock().unwrap().is_empty());
    }
    // Nor a token in the query.
    let path = format!("/v1/policy?access_token={ADMIN_TOKEN}&authorization={ADMIN_TOKEN}");
    let (response, _) = send(&layer, request(&path, &[])).await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn without_authentication_the_layer_lets_everybody_in_as_an_admin() {
    for transport in [Transport::Rest, Transport::Grpc] {
        let layer = layer(&AuthMode::None, transport);
        for headers in [vec![], vec!["Bearer whatever"], vec!["a", "b"]] {
            let (response, seen) = send(&layer, request("/v1/policy", &headers)).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                seen.lock().unwrap()[0].0.as_ref().unwrap(),
                &Principal::anonymous_admin()
            );
        }
    }
}

#[tokio::test]
async fn every_request_gets_an_id_and_keeps_one_it_has() {
    let layer = layer(&tokens(), Transport::Rest);
    let mut ids = Vec::new();
    for _ in 0..3 {
        let (_, seen) = send(&layer, request("/v1/x", &[&bearer(VIEWER_TOKEN)])).await;
        ids.push(seen.lock().unwrap()[0].1.clone().unwrap().to_string());
    }
    assert_eq!(ids, ["node-a-1", "node-a-2", "node-a-3"]);

    // A layer further out named the request already: that name stays,
    // for the handler and for a refusal.
    let outer = RequestIds::new("outer").next();
    let mut named = request("/v1/x", &[&bearer(VIEWER_TOKEN)]);
    named.extensions_mut().insert(outer.clone());
    let (_, seen) = send(&layer, named).await;
    assert_eq!(seen.lock().unwrap()[0].1.as_ref(), Some(&outer));

    let mut refused = request("/v1/x", &[]);
    refused.extensions_mut().insert(outer.clone());
    let (response, _) = send(&layer, refused).await;
    assert_eq!(response.headers()["x-request-id"], "outer-1");
}

#[tokio::test]
async fn the_layer_works_in_front_of_an_axum_router() {
    use axum::routing::get;
    use axum::{Extension, Router};

    async fn whoami(Extension(who): Extension<Principal>) -> String {
        format!("{} {}", who.subject, who.role)
    }
    async fn policy(Extension(who): Extension<Principal>) -> Result<&'static str, ApiError> {
        authorize(&who, Operation::SetPolicy, None)?;
        Ok("set")
    }

    let app = Router::new()
        .route("/whoami", get(whoami))
        .route("/policy", get(policy))
        .route("/healthz", get(|| async { "ok" }))
        .layer(layer(&tokens(), Transport::Rest).allow_anonymous("/healthz"));
    let call = |path: &'static str, token: Option<&'static str>| {
        let app = app.clone();
        async move {
            let headers: Vec<String> = token.map(bearer).into_iter().collect();
            let headers: Vec<&str> = headers.iter().map(String::as_str).collect();
            let response = app.oneshot(request(path, &headers)).await.unwrap();
            (response.status(), text_of(response).await)
        }
    };

    assert_eq!(call("/healthz", None).await, (StatusCode::OK, "ok".into()));
    assert_eq!(call("/whoami", None).await.0, StatusCode::UNAUTHORIZED);
    assert_eq!(
        call("/whoami", Some(USER_TOKEN)).await,
        (StatusCode::OK, "uma user".into())
    );
    // Known, and not allowed: 403, and the body says which role.
    let (status, body) = call("/policy", Some(USER_TOKEN)).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let body: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(body["code"], "PERMISSION_DENIED");
    assert!(body["message"].as_str().unwrap().contains("admin"));
    assert_eq!(
        call("/policy", Some(VIEWER_TOKEN)).await.0,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        call("/policy", Some(ADMIN_TOKEN)).await,
        (StatusCode::OK, "set".into())
    );
    assert_eq!(call("/policy", None).await.0, StatusCode::UNAUTHORIZED);
}
