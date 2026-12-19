//! Lists in pages: the tokens, what they refuse, and above all that a
//! listing paged to its end is the same, whole and exact, however it is
//! paged, whatever is written meanwhile, and on every run.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use topsched_api::config::Limits;
use topsched_api::pagination::{
    FilterHash, NoFilter, Page, PageFilter, PageToken, Pager, EXPIRED, SCAN_BUDGET, TOKEN_VERSION,
};
use topsched_api::topsched_engine::topsched_store::codec::{AnyCodec, Codec, SCHEMA_V1};
use topsched_api::topsched_engine::topsched_store::keys::{Key, KeyKind};
use topsched_api::topsched_engine::topsched_store::txn::{Op, TxnRequest};
use topsched_api::topsched_engine::topsched_store::{KvStore, MemoryStore};
use topsched_api::topsched_model::ids::Revision;
use topsched_api::ApiError;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Item {
    n: u32,
    colour: String,
}

fn colour(n: u32) -> &'static str {
    ["red", "green", "blue"][n as usize % 3]
}

fn key(n: u32) -> Vec<u8> {
    Key::new(KeyKind::Queue, format!("q-{n:06}"))
        .unwrap()
        .to_bytes()
}

fn encode(item: &Item) -> Vec<u8> {
    AnyCodec::default().encode(item, SCHEMA_V1).unwrap()
}

/// Puts items `ns` in, one transaction per thousand.
fn put(store: &MemoryStore, ns: impl IntoIterator<Item = u32>, tag: &str) {
    let ops: Vec<Op> = ns
        .into_iter()
        .map(|n| {
            Op::put(
                key(n),
                encode(&Item {
                    n,
                    colour: format!("{}{tag}", colour(n)),
                }),
            )
        })
        .collect();
    for chunk in ops.chunks(1_000) {
        store
            .txn(TxnRequest::when([]).then(chunk.to_vec()))
            .unwrap();
    }
}

fn delete(store: &MemoryStore, ns: impl IntoIterator<Item = u32>) {
    let ops: Vec<Op> = ns.into_iter().map(|n| Op::delete(key(n))).collect();
    store.txn(TxnRequest::when([]).then(ops)).unwrap();
}

/// A store of items `0..count`, and noise of other kinds around them.
fn store_of(count: u32) -> MemoryStore {
    let store = MemoryStore::default();
    put(&store, 0..count, "");
    // Keys of the kinds before and after: never listed.
    store
        .txn(TxnRequest::when([]).then([
            Op::put(
                Key::new(KeyKind::PriorityClass, "zz").unwrap().to_bytes(),
                encode(&Item {
                    n: 9,
                    colour: "x".into(),
                }),
            ),
            Op::put(
                Key::new(KeyKind::Tenant, "aa").unwrap().to_bytes(),
                encode(&Item {
                    n: 9,
                    colour: "x".into(),
                }),
            ),
        ]))
        .unwrap();
    store
}

fn pager() -> Pager {
    pager_with(Limits::default())
}

fn pager_with(limits: Limits) -> Pager {
    Pager::new(&limits, "test-1")
}

/// Items of one colour.
#[derive(Clone, Copy)]
struct Colour(&'static str);

impl PageFilter<Item> for Colour {
    fn fingerprint(&self, hash: &mut FilterHash) {
        hash.field("colour", &self.0);
    }

    fn matches(&self, item: &Item) -> bool {
        item.colour.starts_with(self.0)
    }
}

/// Every page of a listing, from the first, `page_size` at a time, with
/// `between` run before each page after the first.
fn list_all<F: PageFilter<Item>>(
    store: &MemoryStore,
    filters: &F,
    page_size: u32,
    mut between: impl FnMut(usize),
) -> (Vec<Page<(Item, Revision)>>, Vec<Item>) {
    let pager = pager();
    let mut pages = Vec::new();
    let mut token: Option<String> = None;
    loop {
        if !pages.is_empty() {
            between(pages.len());
        }
        let page = pager
            .read_page::<Item, F>(store, KeyKind::Queue, filters, page_size, token.as_deref())
            .unwrap();
        let effective = if page_size == 0 {
            Limits::default().default_page_size
        } else {
            page_size
        };
        assert!(page.items.len() <= effective as usize);
        token = page.next_token.clone();
        pages.push(page);
        if token.is_none() {
            break;
        }
        assert!(pages.len() < 100_000, "the listing does not end");
    }
    let items = pages
        .iter()
        .flat_map(|page| page.items.iter().map(|(item, _)| item.clone()))
        .collect();
    (pages, items)
}

fn numbers(items: &[Item]) -> Vec<u32> {
    items.iter().map(|item| item.n).collect()
}

// ---------------------------------------------------------------------
// Tokens
// ---------------------------------------------------------------------

#[test]
fn a_token_round_trips_and_starts_with_its_version() {
    let token = PageToken {
        version: TOKEN_VERSION,
        revision: Revision::new(77),
        kind: KeyKind::Allocation,
        after_key: b"/v1/allocation/w1-c3".to_vec(),
        filter_hash: 0xdead_beef,
    };
    let text = token.encode();
    assert!(text
        .bytes()
        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
    assert!(text.starts_with("01"), "{text}");
    assert_eq!(PageToken::decode(&text), Ok(token.clone()));
    // Postcard bytes, as hex.
    let bytes = postcard::to_allocvec(&token).unwrap();
    assert_eq!(text.len(), bytes.len() * 2);
}

fn token_error(text: &str) -> String {
    match PageToken::decode(text) {
        Err(ApiError::InvalidArgument { path, message }) => {
            assert_eq!(path, "page_token");
            message
        }
        other => panic!("{text:?}: {other:?}"),
    }
}

#[test]
fn a_token_that_is_not_one_is_refused_at_page_token() {
    let good = PageToken {
        version: TOKEN_VERSION,
        revision: Revision::new(5),
        kind: KeyKind::Queue,
        after_key: key(3),
        filter_hash: 1,
    }
    .encode();
    let bad = [
        "".to_owned(),
        "0".to_owned(),
        "zz".to_owned(),
        good.to_uppercase(),
        format!("{good}0"),
        // Bytes left over.
        format!("{good}00"),
        // Cut short.
        good[..good.len() - 2].to_owned(),
        "01".to_owned(),
        "not a token".to_owned(),
        "a".repeat(10_000),
    ];
    for text in &bad {
        let message = token_error(text);
        assert!(!message.is_empty());
    }
    // Another version is named as such.
    let mut other = good.clone();
    other.replace_range(0..2, "02");
    assert!(
        token_error(&other).contains("version 2"),
        "{}",
        token_error(&other)
    );
}

#[test]
fn fnv1a_is_the_standard_one() {
    // The published test vectors of 64-bit FNV-1a.
    let hash = |bytes: &[u8]| FilterHash::default().bytes(bytes).finish();
    assert_eq!(hash(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(hash(b"a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(hash(b"foobar"), 0x8594_4171_f739_67e8);
    // Fields are framed: moving a byte from name to value changes it.
    let mut a = FilterHash::default();
    a.field("ab", &"c");
    let mut b = FilterHash::default();
    b.field("a", &"bc");
    assert_ne!(a.finish(), b.finish());
    assert_eq!(
        <NoFilter as PageFilter<Item>>::filter_hash(&NoFilter),
        hash(b"")
    );
}

// ---------------------------------------------------------------------
// Consistency
// ---------------------------------------------------------------------

#[test]
fn every_page_size_gives_the_same_whole_listing() {
    let store = store_of(257);
    let expected: Vec<u32> = (0..257).collect();
    for size in [1, 2, 3, 7, 64, 100, 256, 257, 258, 1_000] {
        let (pages, items) = list_all(&store, &NoFilter, size, |_| {});
        assert_eq!(numbers(&items), expected, "page size {size}");
        // Every page but the last is full: nothing is filtered out.
        for page in &pages[..pages.len() - 1] {
            assert_eq!(page.items.len(), size as usize);
        }
        // One revision for the whole listing.
        assert!(pages.iter().all(|page| page.revision == pages[0].revision));
        assert_eq!(pages[0].revision, store.current_revision());
        let expected_pages = 257_usize.div_ceil(size as usize);
        // At most one empty page at the end.
        assert!(
            pages.len() == expected_pages || pages.len() == expected_pages + 1,
            "page size {size}: {} pages",
            pages.len()
        );
    }
    // The default page size, when none is asked for.
    let (pages, items) = list_all(&store, &NoFilter, 0, |_| {});
    assert_eq!(pages[0].items.len(), 100);
    assert_eq!(items.len(), 257);
}

#[test]
fn the_same_store_gives_the_same_pages_and_tokens_on_every_run() {
    type Run = Vec<(Vec<u32>, Option<String>, Revision)>;
    let runs: Vec<Run> = (0..3)
        .map(|_| {
            let store = store_of(500);
            let (pages, _) = list_all(&store, &Colour("blue"), 37, |_| {});
            pages
                .into_iter()
                .map(|page| {
                    let ns = page.items.iter().map(|(item, _)| item.n).collect();
                    (ns, page.next_token, page.revision)
                })
                .collect()
        })
        .collect();
    assert_eq!(runs[0], runs[1]);
    assert_eq!(runs[1], runs[2]);
    assert!(runs[0].len() > 2);
}

#[test]
fn a_token_read_twice_gives_the_same_page() {
    let store = store_of(100);
    let pager = pager();
    let first = pager
        .read_page::<Item, _>(&store, KeyKind::Queue, &NoFilter, 10, None)
        .unwrap();
    let token = first.next_token.unwrap();
    let again = || {
        pager
            .read_page::<Item, _>(&store, KeyKind::Queue, &NoFilter, 10, Some(&token))
            .unwrap()
    };
    let a = again();
    put(&store, 0..100, "-changed");
    delete(&store, 10..20);
    let b = again();
    assert_eq!(a, b);
    assert_eq!(
        numbers(&a.items.iter().map(|(i, _)| i.clone()).collect::<Vec<_>>()),
        (10..20).collect::<Vec<_>>()
    );
}

#[test]
fn writes_while_paging_change_nothing_of_the_listing() {
    let store = store_of(300);
    let at_start: BTreeMap<u32, Item> = (0..300)
        .map(|n| {
            (
                n,
                Item {
                    n,
                    colour: colour(n).to_owned(),
                },
            )
        })
        .collect();
    let mut next_new = 300;
    let (pages, items) = list_all(&store, &NoFilter, 25, |page| {
        // Before every page: new keys, behind and ahead of the cursor;
        // keys deleted, behind and ahead; every value rewritten.
        put(&store, [next_new, next_new + 1], "-new");
        next_new += 2;
        let n = (page as u32 * 25 + 40) % 300;
        delete(&store, [n, (n + 150) % 300]);
        put(&store, 0..300, "-rewritten");
    });
    // Exactly what there was at the first page's revision: no key the
    // writes added, every key they deleted, every value as it was.
    let listed: BTreeMap<u32, Item> = items.into_iter().map(|item| (item.n, item)).collect();
    assert_eq!(listed, at_start);
    assert!(pages.iter().all(|page| page.revision == pages[0].revision));
    // Each item with the revision it was written at, then: the first.
    for page in &pages {
        for (_, revision) in &page.items {
            assert!(*revision <= pages[0].revision);
        }
    }
    // And a listing begun now sees the store as it is now.
    let (_, now) = list_all(&store, &NoFilter, 1_000, |_| {});
    assert!(now.len() > 300 - 2 * pages.len());
    assert!(now
        .iter()
        .all(|item| item.colour.ends_with("-rewritten") || item.colour.ends_with("-new")));
}

#[test]
fn listings_at_different_revisions_do_not_disturb_each_other() {
    let store = store_of(60);
    let pager = pager();
    let first = pager
        .read_page::<Item, _>(&store, KeyKind::Queue, &NoFilter, 20, None)
        .unwrap();
    delete(&store, 0..60);
    put(&store, 1_000..1_010, "");
    let second = pager
        .read_page::<Item, _>(&store, KeyKind::Queue, &NoFilter, 20, None)
        .unwrap();
    assert_ne!(first.revision, second.revision);
    assert_eq!(second.items.len(), 10);
    assert!(second.is_last());
    // The older listing goes on at its own revision.
    let mut token = first.next_token.clone();
    let mut older = numbers(
        &first
            .items
            .iter()
            .map(|(i, _)| i.clone())
            .collect::<Vec<_>>(),
    );
    while let Some(text) = token {
        let page = pager
            .read_page::<Item, _>(&store, KeyKind::Queue, &NoFilter, 20, Some(&text))
            .unwrap();
        older.extend(page.items.iter().map(|(item, _)| item.n));
        token = page.next_token;
    }
    assert_eq!(older, (0..60).collect::<Vec<_>>());
}

#[test]
fn filtered_listings_are_whole_and_in_order() {
    let store = store_of(301);
    for (name, wanted) in [("red", 0), ("green", 1), ("blue", 2)] {
        let expected: Vec<u32> = (0..301).filter(|n| n % 3 == wanted).collect();
        for size in [1, 4, 50, 1_000] {
            let (pages, items) = list_all(&store, &Colour(name), size, |_| {});
            assert_eq!(numbers(&items), expected, "{name} by {size}");
            assert!(items.iter().all(|item| item.colour == name));
            assert!(pages.iter().all(|page| page.items.len() <= size as usize));
        }
    }
    let (_, none) = list_all(&store, &Colour("purple"), 10, |_| {});
    assert!(none.is_empty());
}

#[test]
fn a_page_reads_a_bounded_number_of_keys_and_short_pages_are_not_the_end() {
    let count = SCAN_BUDGET as u32 * 2 + 500;
    let store = MemoryStore::default();
    put(&store, 0..count, "");
    // Only the last three match.
    put(&store, count - 3..count, "-rare");
    struct Rare;
    impl PageFilter<Item> for Rare {
        fn fingerprint(&self, hash: &mut FilterHash) {
            hash.field("rare", &true);
        }
        fn matches(&self, item: &Item) -> bool {
            item.colour.ends_with("-rare")
        }
    }
    let (pages, items) = list_all(&store, &Rare, 10, |_| {});
    assert_eq!(numbers(&items), vec![count - 3, count - 2, count - 1]);
    // The first pages read their budget and found nothing, and still
    // said there was more.
    assert!(pages.len() >= 3, "{} pages", pages.len());
    assert!(pages[0].items.is_empty());
    assert!(pages[0].next_token.is_some());
}

// ---------------------------------------------------------------------
// What a token is checked against
// ---------------------------------------------------------------------

fn first_token<F: PageFilter<Item>>(store: &MemoryStore, filters: &F) -> String {
    pager()
        .read_page::<Item, F>(store, KeyKind::Queue, filters, 5, None)
        .unwrap()
        .next_token
        .unwrap()
}

#[test]
fn a_token_with_other_filters_is_refused() {
    let store = store_of(50);
    let token = first_token(&store, &Colour("red"));
    let result =
        pager().read_page::<Item, _>(&store, KeyKind::Queue, &Colour("blue"), 5, Some(&token));
    assert!(
        matches!(&result, Err(ApiError::InvalidArgument { path, message })
            if path == "page_token" && message.contains("other filters")),
        "{result:?}"
    );
    let result = pager().read_page::<Item, _>(&store, KeyKind::Queue, &NoFilter, 5, Some(&token));
    assert!(matches!(result, Err(ApiError::InvalidArgument { .. })));
    // The same filters are welcome, with any page size.
    pager()
        .read_page::<Item, _>(&store, KeyKind::Queue, &Colour("red"), 17, Some(&token))
        .unwrap();
}

#[test]
fn a_token_of_another_kind_or_forged_key_is_refused() {
    let store = store_of(50);
    let token = first_token(&store, &NoFilter);
    let result = pager().read_page::<Item, _>(&store, KeyKind::Tenant, &NoFilter, 5, Some(&token));
    assert!(
        matches!(&result, Err(ApiError::InvalidArgument { path, message })
            if path == "page_token" && message.contains("queue")),
        "{result:?}"
    );
    let mut forged = PageToken::decode(&token).unwrap();
    forged.after_key = Key::new(KeyKind::Tenant, "aa").unwrap().to_bytes();
    let result =
        pager().read_page::<Item, _>(&store, KeyKind::Queue, &NoFilter, 5, Some(&forged.encode()));
    assert!(matches!(&result, Err(ApiError::InvalidArgument { path, .. }) if path == "page_token"));
    // Ahead of the store.
    let mut future = PageToken::decode(&token).unwrap();
    future.revision = Revision::new(store.current_revision().get() + 10);
    let result =
        pager().read_page::<Item, _>(&store, KeyKind::Queue, &NoFilter, 5, Some(&future.encode()));
    assert!(
        matches!(&result, Err(ApiError::InvalidArgument { path, message })
            if path == "page_token" && message.contains("not reached")),
        "{result:?}"
    );
}

#[test]
fn a_token_whose_revision_was_compacted_has_expired() {
    let store = store_of(50);
    let token = first_token(&store, &NoFilter);
    let revision = PageToken::decode(&token).unwrap().revision;
    put(&store, 0..5, "-later");
    // Compacted to the token's own revision: it still reads.
    store.compact(revision).unwrap();
    pager()
        .read_page::<Item, _>(&store, KeyKind::Queue, &NoFilter, 5, Some(&token))
        .unwrap();
    // Past it: the listing must start over.
    store.compact(store.current_revision()).unwrap();
    let result = pager().read_page::<Item, _>(&store, KeyKind::Queue, &NoFilter, 5, Some(&token));
    assert_eq!(result, Err(ApiError::failed_precondition(EXPIRED)));
    assert_eq!(EXPIRED, "page token expired; restart listing");
    // And so it can.
    let (_, items) = list_all(&store, &NoFilter, 5, |_| {});
    assert_eq!(items.len(), 50);
}

#[test]
fn page_sizes_are_held_to_the_limits() {
    let limits = Limits {
        default_page_size: 7,
        max_page_size: 20,
        ..Limits::default()
    };
    let pager = pager_with(limits);
    assert_eq!(pager.page_size(0), Ok(7));
    assert_eq!(pager.page_size(20), Ok(20));
    assert!(matches!(
        pager.page_size(21),
        Err(ApiError::InvalidArgument { path, .. }) if path == "page_size"
    ));
    let store = store_of(30);
    let page = pager
        .read_page::<Item, _>(&store, KeyKind::Queue, &NoFilter, 0, None)
        .unwrap();
    assert_eq!(page.items.len(), 7);
    assert!(pager
        .read_page::<Item, _>(&store, KeyKind::Queue, &NoFilter, 21, None)
        .is_err());
    // An empty token is no token.
    let page = pager
        .read_page::<Item, _>(&store, KeyKind::Queue, &NoFilter, 0, Some(""))
        .unwrap();
    assert_eq!(page.items[0].0.n, 0);
}

#[test]
fn an_empty_kind_is_one_empty_last_page() {
    let store = store_of(10);
    let page = pager()
        .read_page::<Item, _>(&store, KeyKind::Reservation, &NoFilter, 10, None)
        .unwrap();
    assert!(page.items.is_empty());
    assert!(page.is_last());
    assert_eq!(page.revision, store.current_revision());
}

#[test]
fn a_value_that_is_not_the_listed_type_is_an_internal_error() {
    let store = store_of(3);
    store
        .txn(
            TxnRequest::when([]).then([Op::put(
                key(1),
                AnyCodec::default()
                    .encode(&"just a string", SCHEMA_V1)
                    .unwrap(),
            )]),
        )
        .unwrap();
    let result = pager().read_page::<Item, _>(&store, KeyKind::Queue, &NoFilter, 10, None);
    assert!(
        matches!(&result, Err(ApiError::Internal { request_id }) if request_id == "test-1"),
        "{result:?}"
    );
}

// ---------------------------------------------------------------------
// Lists in memory
// ---------------------------------------------------------------------

#[test]
fn a_list_in_memory_pages_the_same_way() {
    let items: Vec<(Vec<u8>, u32)> = (0..95_u32).map(|n| (n.to_be_bytes().to_vec(), n)).collect();
    struct Even;
    impl PageFilter<u32> for Even {
        fn fingerprint(&self, hash: &mut FilterHash) {
            hash.field("even", &true);
        }
        fn matches(&self, n: &u32) -> bool {
            n.is_multiple_of(2)
        }
    }
    for size in [1, 10, 48, 1_000] {
        let mut token: Option<String> = None;
        let mut all = Vec::new();
        let mut pages = 0;
        loop {
            let page = pager()
                .page_in_memory(
                    items.clone(),
                    KeyKind::Topology,
                    &Even,
                    size,
                    token.as_deref(),
                    Revision::new(4),
                )
                .unwrap();
            pages += 1;
            all.extend(page.items);
            token = page.next_token;
            if token.is_none() {
                break;
            }
        }
        assert_eq!(
            all,
            (0..95).filter(|n| n % 2 == 0).collect::<Vec<_>>(),
            "{size}"
        );
        // No empty page at the end of a list in memory.
        assert_eq!(pages, 48_usize.div_ceil(size as usize), "{size}");
    }
    // Its tokens are of its kind and filters.
    let first = pager()
        .page_in_memory(
            items.clone(),
            KeyKind::Topology,
            &Even,
            5,
            None,
            Revision::new(4),
        )
        .unwrap();
    let token = first.next_token.unwrap();
    assert!(pager()
        .page_in_memory(
            items.clone(),
            KeyKind::Topology,
            &NoFilter,
            5,
            Some(&token),
            Revision::new(4)
        )
        .is_err());
    assert!(pager()
        .page_in_memory(
            items,
            KeyKind::Queue,
            &Even,
            5,
            Some(&token),
            Revision::new(4)
        )
        .is_err());
}
