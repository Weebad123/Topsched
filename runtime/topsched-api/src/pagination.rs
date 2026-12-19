//! Lists in pages, with opaque, versioned page tokens.
//!
//! A list is read **at one revision**. The first page reads at the
//! store's current revision; its token carries that revision and the last
//! key it read, and every later page reads at the same revision after
//! that key. A listing paged to its end therefore holds every object that
//! existed at the revision of its first page, each once, whatever was
//! written meanwhile.
//!
//! # The token
//!
//! A [`PageToken`] is postcard bytes, written as lower-case hexadecimal
//! so that it travels as the schema's `page_token` string:
//!
//! | Field | Meaning |
//! | --- | --- |
//! | `version` | The token's format, [`TOKEN_VERSION`]. |
//! | `revision` | The revision the listing is read at. |
//! | `kind` | The kind of key the listing reads. |
//! | `after_key` | The last key the listing has read. |
//! | `filter_hash` | The FNV-1a hash of the listing's filters. |
//!
//! Clients pass tokens back as they came. A token that does not decode,
//! is of another version or kind, names a key outside its kind, a
//! revision the store has not reached, or other filters than the request
//! it comes with is refused with [`ApiError::InvalidArgument`] at
//! `page_token`. A token whose revision has been compacted away is
//! [`ApiError::FailedPrecondition`]: the listing must start over.
//!
//! # Pages
//!
//! Filters are applied as keys are read, so a page holds the matching
//! objects among the keys it read. A page reads at most [`SCAN_BUDGET`]
//! keys, and so may hold fewer than the page size even when more follow:
//! **only a page without a next token is the last.** A next token may
//! also lead to an empty last page.

use std::fmt::{self, Write as _};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use topsched_engine::topsched_store::codec::{AnyCodec, Codec, SCHEMA_V1};
use topsched_engine::topsched_store::keys::{prefix, KeyKind};
use topsched_engine::topsched_store::{KvStore, StoreError};
use topsched_model::ids::Revision;

use crate::config::Limits;
use crate::errors::ApiError;

/// The format of the tokens this server writes and reads.
pub const TOKEN_VERSION: u8 = 1;

/// The most keys one page reads, matching or not.
pub const SCAN_BUDGET: usize = 10_000;

/// The most keys one range read of the store asks for.
const MAX_CHUNK: u32 = 1_000;

/// The field a bad token is reported at.
pub const TOKEN_PATH: &str = "page_token";

/// The field a bad page size is reported at.
pub const PAGE_SIZE_PATH: &str = "page_size";

/// The message of a token whose revision has been compacted away.
pub const EXPIRED: &str = "page token expired; restart listing";

/// Where a listing has got to. See the [module documentation](self).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageToken {
    /// The token's format: [`TOKEN_VERSION`].
    pub version: u8,
    /// The revision the listing is read at.
    pub revision: Revision,
    /// The kind of key the listing reads.
    pub kind: KeyKind,
    /// The last key read.
    pub after_key: Vec<u8>,
    /// The FNV-1a hash of the listing's filters.
    pub filter_hash: u64,
}

fn bad_token(message: impl Into<String>) -> ApiError {
    ApiError::invalid_argument(TOKEN_PATH, message)
}

impl PageToken {
    /// The token as the client is given it.
    #[must_use]
    pub fn encode(&self) -> String {
        // A token is a handful of plain fields: postcard cannot fail on
        // it.
        let bytes = postcard::to_allocvec(self).unwrap_or_default();
        let mut text = String::with_capacity(bytes.len() * 2);
        for byte in bytes {
            let _ = write!(text, "{byte:02x}");
        }
        text
    }

    /// The token a client sent. Checks its form and version only; what
    /// it must agree with is checked by [`Pager`].
    ///
    /// # Errors
    ///
    /// [`ApiError::InvalidArgument`] at `page_token` if it is not hex,
    /// not a token, has bytes left over or is of another version.
    pub fn decode(text: &str) -> Result<Self, ApiError> {
        let malformed = || bad_token("not a page token this server issued");
        if !text.len().is_multiple_of(2) || text.len() > 2 * 4_096 {
            return Err(malformed());
        }
        let nibble = |byte: u8| match byte {
            b'0'..=b'9' => Some(byte - b'0'),
            b'a'..=b'f' => Some(byte - b'a' + 10),
            _ => None,
        };
        let bytes = text
            .as_bytes()
            .chunks(2)
            .map(|pair| Some((nibble(pair[0])? << 4) | nibble(pair[1])?))
            .collect::<Option<Vec<u8>>>()
            .ok_or_else(malformed)?;
        // The version is the first byte whatever follows, so that a token
        // of another version is named as such.
        match bytes.first() {
            Some(&TOKEN_VERSION) => {}
            Some(&other) => {
                return Err(bad_token(format!(
                    "page token version {other} is not supported; this server reads version \
                     {TOKEN_VERSION}"
                )))
            }
            None => return Err(malformed()),
        }
        match postcard::take_from_bytes::<Self>(&bytes) {
            Ok((token, [])) => Ok(token),
            _ => Err(malformed()),
        }
    }
}

// ---------------------------------------------------------------------
// Filters
// ---------------------------------------------------------------------

/// FNV-1a, 64 bits: what a listing's filters are fingerprinted with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FilterHash(u64);

impl Default for FilterHash {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl FilterHash {
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    /// Hashes `bytes` in.
    pub fn bytes(&mut self, bytes: &[u8]) -> &mut Self {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
        self
    }

    /// Hashes in one field of a filter: its name, and its value as
    /// text, each with its length in front, so that no two lists of
    /// fields hash the same bytes.
    pub fn field(&mut self, name: &str, value: &dyn fmt::Display) -> &mut Self {
        let value = value.to_string();
        self.bytes(&(name.len() as u64).to_le_bytes())
            .bytes(name.as_bytes())
            .bytes(&(value.len() as u64).to_le_bytes())
            .bytes(value.as_bytes())
    }

    /// The hash.
    #[must_use]
    pub fn finish(&self) -> u64 {
        self.0
    }
}

/// The filters of a listing of `T`.
pub trait PageFilter<T> {
    /// Hashes the filters in. Two filters that select differently must
    /// hash differently; the same filters, however written, the same.
    fn fingerprint(&self, hash: &mut FilterHash);

    /// Whether `item` is listed.
    fn matches(&self, item: &T) -> bool;

    /// The FNV-1a hash of the filters.
    fn filter_hash(&self) -> u64 {
        let mut hash = FilterHash::default();
        self.fingerprint(&mut hash);
        hash.finish()
    }
}

/// No filters: everything is listed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoFilter;

impl<T> PageFilter<T> for NoFilter {
    fn fingerprint(&self, _hash: &mut FilterHash) {}

    fn matches(&self, _item: &T) -> bool {
        true
    }
}

// ---------------------------------------------------------------------
// Pages
// ---------------------------------------------------------------------

/// Which page of a list to return.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PageRequest {
    /// The most items to return; zero asks for the default.
    pub page_size: u32,
    /// Where to continue: the token of the page before, or none for the
    /// first page.
    pub token: Option<String>,
}

impl PageRequest {
    /// The first page, of the default size.
    #[must_use]
    pub fn first() -> Self {
        Self::default()
    }

    /// The first page, of `page_size` items.
    #[must_use]
    pub fn of(page_size: u32) -> Self {
        Self {
            page_size,
            token: None,
        }
    }

    /// The page after the one whose token is `token`, of `page_size`
    /// items.
    #[must_use]
    pub fn after(page_size: u32, token: impl Into<String>) -> Self {
        Self {
            page_size,
            token: Some(token.into()),
        }
    }
}

/// One page of a list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Page<T> {
    /// The items, in key order.
    pub items: Vec<T>,
    /// The token of the next page; none on the last page.
    pub next_token: Option<String>,
    /// The revision the listing is read at.
    pub revision: Revision,
}

impl<T> Page<T> {
    /// The same page, with `f` applied to every item.
    pub fn map<U>(self, f: impl FnMut(T) -> U) -> Page<U> {
        Page {
            items: self.items.into_iter().map(f).collect(),
            next_token: self.next_token,
            revision: self.revision,
        }
    }

    /// Whether this is the last page.
    #[must_use]
    pub fn is_last(&self) -> bool {
        self.next_token.is_none()
    }
}

/// Reads pages of lists: of the store's keys of one kind, or of a list
/// held in memory. One per request.
#[derive(Clone, Debug)]
pub struct Pager {
    default_page_size: u32,
    max_page_size: u32,
    request_id: String,
}

impl Pager {
    /// A pager for the request `request_id`, with the page sizes of
    /// `limits`.
    #[must_use]
    pub fn new(limits: &Limits, request_id: impl Into<String>) -> Self {
        Self {
            default_page_size: limits.default_page_size.max(1),
            max_page_size: limits.max_page_size.max(1),
            request_id: request_id.into(),
        }
    }

    /// The page size a request asks for: the default for zero.
    ///
    /// # Errors
    ///
    /// [`ApiError::InvalidArgument`] at `page_size` above the largest.
    pub fn page_size(&self, requested: u32) -> Result<u32, ApiError> {
        match requested {
            0 => Ok(self.default_page_size.min(self.max_page_size)),
            size if size <= self.max_page_size => Ok(size),
            size => Err(ApiError::invalid_argument(
                PAGE_SIZE_PATH,
                format!("{size} is above the largest page, {}", self.max_page_size),
            )),
        }
    }

    /// The token a request carries, checked against the listing it
    /// continues.
    fn continued(
        &self,
        token: Option<&str>,
        kind: KeyKind,
        filter_hash: u64,
    ) -> Result<Option<PageToken>, ApiError> {
        let Some(text) = token.filter(|text| !text.is_empty()) else {
            return Ok(None);
        };
        let token = PageToken::decode(text)?;
        if token.kind != kind {
            return Err(bad_token(format!(
                "the token continues a listing of {}, not of {}",
                token.kind.segment(),
                kind.segment()
            )));
        }
        if token.filter_hash != filter_hash {
            return Err(bad_token(
                "the token was issued for other filters; send the filters of the first page",
            ));
        }
        Ok(Some(token))
    }

    fn store_error(&self, error: StoreError) -> ApiError {
        match error {
            StoreError::Compacted { .. } => ApiError::failed_precondition(EXPIRED),
            StoreError::FutureRevision { .. } => {
                bad_token("the token names a revision the store has not reached")
            }
            other => ApiError::from_store(other, &self.request_id),
        }
    }

    /// One page of the keys of `kind` in `store`, decoded as `T`, with
    /// the revision each was last written at, of those `filters` match.
    /// See the [module documentation](self).
    ///
    /// # Errors
    ///
    /// * [`ApiError::InvalidArgument`] at `page_size` or `page_token`, as
    ///   the [module documentation](self) says.
    /// * [`ApiError::FailedPrecondition`], "page token expired; restart
    ///   listing", if the token's revision has been compacted away.
    /// * [`ApiError::Internal`] for a stored value that is not a `T`, and
    ///   as [`ApiError::from_store`] for other errors of the store.
    pub fn read_page<T, F>(
        &self,
        store: &dyn KvStore,
        kind: KeyKind,
        filters: &F,
        page_size: u32,
        token: Option<&str>,
    ) -> Result<Page<(T, Revision)>, ApiError>
    where
        T: DeserializeOwned,
        F: PageFilter<T> + ?Sized,
    {
        let page_size = self.page_size(page_size)?;
        let filter_hash = filters.filter_hash();
        let prefix = prefix(kind);
        let (mut at, mut cursor) = match self.continued(token, kind, filter_hash)? {
            Some(token) => {
                if !token.after_key.starts_with(&prefix) || token.after_key.len() == prefix.len()
                {
                    return Err(bad_token(format!(
                        "the token's key is not a key of {}",
                        kind.segment()
                    )));
                }
                (Some(token.revision), Some(token.after_key))
            }
            None => (None, None),
        };

        let want = page_size as usize;
        let mut items = Vec::with_capacity(want.min(1_024));
        let mut scanned = 0_usize;
        let codec = AnyCodec::default();
        let more = loop {
            let left = u32::try_from(want - items.len()).unwrap_or(u32::MAX);
            let chunk = left.clamp(1, MAX_CHUNK);
            let page = store
                .range(&prefix, at, cursor.as_deref(), chunk)
                .map_err(|error| self.store_error(error))?;
            at = Some(page.revision);
            let read = page.kvs.len();
            let mut consumed = 0_usize;
            for kv in page.kvs {
                consumed += 1;
                scanned += 1;
                let value: T = codec.decode_as(&kv.value, SCHEMA_V1).map_err(|error| {
                    let key = String::from_utf8_lossy(&kv.key);
                    ApiError::internal(&format_args!("{key}: {error}"), &self.request_id)
                })?;
                let revision = kv.mod_revision;
                cursor = Some(kv.key);
                if filters.matches(&value) {
                    items.push((value, revision));
                    if items.len() == want {
                        break;
                    }
                }
            }
            if items.len() == want {
                // Keys may follow, in this chunk or after it.
                break consumed < read || page.more;
            }
            if !page.more || read == 0 {
                break false;
            }
            if scanned >= SCAN_BUDGET {
                break true;
            }
        };
        let revision = at.unwrap_or_else(|| store.current_revision());
        let next_token = match (more, cursor) {
            (true, Some(after_key)) => Some(
                PageToken {
                    version: TOKEN_VERSION,
                    revision,
                    kind,
                    after_key,
                    filter_hash,
                }
                .encode(),
            ),
            _ => None,
        };
        Ok(Page {
            items,
            next_token,
            revision,
        })
    }

    /// One page of a list held in memory: `items`, each with the key it
    /// sorts by, sorted by key and each key once, as the list stood at
    /// `revision`. Tokens are of `kind`, as for the store's lists.
    ///
    /// For lists that do not change while they are paged, such as the
    /// domains of a topology: a token is taken at its key whatever the
    /// revision it was issued at.
    ///
    /// # Errors
    ///
    /// [`ApiError::InvalidArgument`] at `page_size` or `page_token`.
    pub fn page_in_memory<T, F>(
        &self,
        items: impl IntoIterator<Item = (Vec<u8>, T)>,
        kind: KeyKind,
        filters: &F,
        page_size: u32,
        token: Option<&str>,
        revision: Revision,
    ) -> Result<Page<T>, ApiError>
    where
        F: PageFilter<T> + ?Sized,
    {
        let page_size = self.page_size(page_size)? as usize;
        let filter_hash = filters.filter_hash();
        let after = self
            .continued(token, kind, filter_hash)?
            .map(|token| token.after_key);
        let mut page = Vec::new();
        let mut last_key = None;
        let mut more = false;
        for (key, item) in items {
            if after.as_ref().is_some_and(|after| key <= *after) {
                continue;
            }
            if !filters.matches(&item) {
                continue;
            }
            if page.len() == page_size {
                more = true;
                break;
            }
            last_key = Some(key);
            page.push(item);
        }
        let next_token = match (more, last_key) {
            (true, Some(after_key)) => Some(
                PageToken {
                    version: TOKEN_VERSION,
                    revision,
                    kind,
                    after_key,
                    filter_hash,
                }
                .encode(),
            ),
            _ => None,
        };
        Ok(Page {
            items: page,
            next_token,
            revision,
        })
    }
}
