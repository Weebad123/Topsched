//! That turning authentication off is said in the log, and once.
//!
//! Alone in its file: the warning is once a process, and this is the
//! process in which nothing else has asked for it.

mod common;

use common::{logged, tokens};
use topsched_api::config::AuthMode;
use topsched_api::Authenticator;

#[test]
fn authentication_off_is_warned_of_once() {
    let ((), log) = logged(|| {
        // Tokens: nothing to warn of.
        let _ = Authenticator::from_config(&tokens());
    });
    assert_eq!(log.text(), "");

    let ((), log) = logged(|| {
        for _ in 0..3 {
            let auth = Authenticator::from_config(&AuthMode::None);
            assert!(auth.is_open());
            let _ = auth.authenticate(None).unwrap();
        }
    });
    let lines = log.lines();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains("WARN"), "{}", lines[0]);
    assert!(lines[0].contains("authentication is off"), "{}", lines[0]);
    assert!(lines[0].contains("anonymous administrator"), "{}", lines[0]);

    // Not again, however often it is asked for.
    let ((), log) = logged(|| {
        let _ = Authenticator::from_config(&AuthMode::None);
    });
    assert_eq!(log.text(), "");
}
