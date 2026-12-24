//! Lists, page by page.
//!
//! A list RPC answers one page and the token of the next. [`Pages`]
//! follows the tokens: it asks for the first page, hands out its
//! items, asks for the next with the token the server gave, and so on
//! until the server gives none.
//!
//! * A page may be short, or empty, with more to come: the server
//!   reads a bounded number of keys for a page, and filters after.
//!   Only a page **without a token** is the last.
//! * The server reads every page of a listing at the revision of its
//!   first, so a listing read to its end is everything there was at
//!   that revision, each once, whatever was written meanwhile.
//! * A listing that is left idle until the server has compacted that
//!   revision away fails with
//!   [`FailedPrecondition`](ClientError::FailedPrecondition), "page
//!   token expired; restart listing". Asking the client for the list
//!   again starts a new one.
//!
//! Each page is one call of the client, made again as its retry rules
//! say. After an error a listing has ended.

use std::collections::VecDeque;
use std::fmt;
use std::future::Future;
use std::pin::Pin;

use futures_core::Stream;

use topsched_engine::topsched_core::prelude::Revision;

use super::error::ClientError;

/// Which page to ask for.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PageQuery {
    /// The most items the page should hold; zero asks for the server's
    /// default.
    pub page_size: u32,
    /// The token of the page before; `None` for the first page.
    pub token: Option<String>,
}

/// One page of a list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Page<T> {
    /// The items, in the list's order.
    pub items: Vec<T>,
    /// The token of the next page; `None`, or empty, on the last.
    pub next_token: Option<String>,
    /// The store revision the list is read at, if the server says:
    /// every page of one listing has the same.
    pub revision: Option<Revision>,
}

/// The answer to a [`PageQuery`], on its way.
pub type PageFuture<T> = Pin<Box<dyn Future<Output = Result<Page<T>, ClientError>> + Send>>;

/// Where a listing has got to.
enum Position {
    /// The first page has not been asked for.
    Start,
    /// The page after this token is the next.
    After(String),
    /// The last page has been read, or the listing failed.
    End,
}

/// A list read page by page. See the [module documentation](self).
pub struct Pages<T> {
    fetch: Box<dyn FnMut(PageQuery) -> PageFuture<T> + Send>,
    page_size: u32,
    position: Position,
    /// Read and not yet handed out.
    buffer: VecDeque<T>,
    fetched: u64,
    /// The revision the listing is read at, once a page has said.
    revision: Option<Revision>,
}

impl<T> fmt::Debug for Pages<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pages")
            .field("page_size", &self.page_size)
            .field("buffered", &self.buffer.len())
            .field("pages_fetched", &self.fetched)
            .field("done", &self.is_done())
            .finish_non_exhaustive()
    }
}

impl<T> Pages<T> {
    /// A listing whose pages `fetch` asks for.
    pub fn new(fetch: impl FnMut(PageQuery) -> PageFuture<T> + Send + 'static) -> Self {
        Self {
            fetch: Box::new(fetch),
            page_size: 0,
            position: Position::Start,
            buffer: VecDeque::new(),
            fetched: 0,
            revision: None,
        }
    }

    /// The same listing, asking for pages of `page_size` items; zero
    /// asks for the server's default. The server refuses a size above
    /// its largest.
    #[must_use]
    pub fn page_size(mut self, page_size: u32) -> Self {
        self.page_size = page_size;
        self
    }

    /// How many pages have been asked for and answered.
    #[must_use]
    pub fn pages_fetched(&self) -> u64 {
        self.fetched
    }

    /// The store revision the listing is read at: the server reads
    /// every page of a listing at the revision of its first, so that a
    /// listing read to its end holds what there was at that revision,
    /// each thing once, whatever was written meanwhile. `None` until
    /// the first page is read, and from a server that does not say.
    ///
    /// Two listings with the same revision are of the same moment of
    /// the store.
    #[must_use]
    pub fn revision(&self) -> Option<Revision> {
        self.revision
    }

    /// Whether everything has been handed out: the last page read, and
    /// nothing of it left.
    #[must_use]
    pub fn is_done(&self) -> bool {
        self.buffer.is_empty() && matches!(self.position, Position::End)
    }

    /// Asks for the next page. `Ok(false)` if there is none.
    async fn fetch_next(&mut self) -> Result<bool, ClientError> {
        let token = match std::mem::replace(&mut self.position, Position::End) {
            Position::Start => None,
            Position::After(token) => Some(token),
            Position::End => return Ok(false),
        };
        let query = PageQuery {
            page_size: self.page_size,
            token,
        };
        // Until the answer is here the listing is at its end: an error
        // leaves it there.
        let page = (self.fetch)(query).await?;
        self.fetched += 1;
        if self.revision.is_none() {
            self.revision = page.revision;
        }
        self.buffer.extend(page.items);
        if let Some(token) = page.next_token.filter(|token| !token.is_empty()) {
            self.position = Position::After(token);
        }
        Ok(true)
    }

    /// The next item; `None` when the listing has ended. After an
    /// error it has.
    pub async fn next(&mut self) -> Option<Result<T, ClientError>> {
        loop {
            if let Some(item) = self.buffer.pop_front() {
                return Some(Ok(item));
            }
            match self.fetch_next().await {
                Ok(true) => {}
                Ok(false) => return None,
                Err(error) => return Some(Err(error)),
            }
        }
    }

    /// The rest of the page being read, or else the next page, which
    /// may be empty; `None` when the listing has ended.
    ///
    /// # Errors
    ///
    /// The error of the call. The listing has then ended.
    pub async fn next_page(&mut self) -> Result<Option<Vec<T>>, ClientError> {
        if self.buffer.is_empty() && !self.fetch_next().await? {
            return Ok(None);
        }
        Ok(Some(self.buffer.drain(..).collect()))
    }

    /// The first `limit` items of what is left, or all of it if it is
    /// less. No page is asked for that is not needed.
    ///
    /// # Errors
    ///
    /// The error of the first call that fails; what was read before it
    /// is dropped.
    pub async fn collect_all(mut self, limit: usize) -> Result<Vec<T>, ClientError> {
        let mut items = Vec::new();
        while items.len() < limit {
            match self.next().await {
                Some(item) => items.push(item?),
                None => break,
            }
        }
        Ok(items)
    }
}

impl<T: Send + 'static> Pages<T> {
    /// The listing as a [`Stream`] of its items. After an error the
    /// stream has ended.
    pub fn into_stream(self) -> impl Stream<Item = Result<T, ClientError>> + Send {
        futures_util::stream::unfold(self, |mut pages| async move {
            pages.next().await.map(|item| (item, pages))
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use futures_util::StreamExt;

    use super::*;

    /// What a scripted server was asked.
    type Asked = Arc<Mutex<Vec<PageQuery>>>;

    /// A listing over `pages`: each a page's items, or an error. The
    /// token of page `n` is `t{n}`.
    fn scripted(pages: Vec<Result<Vec<u32>, ClientError>>) -> (Pages<u32>, Asked) {
        let asked = Asked::default();
        let log = asked.clone();
        let total = pages.len();
        let listing = Pages::new(move |query: PageQuery| {
            log.lock().unwrap().push(query.clone());
            let index = match &query.token {
                None => 0,
                Some(token) => token.strip_prefix('t').unwrap().parse::<usize>().unwrap(),
            };
            let page = pages[index].clone().map(|items| Page {
                items,
                next_token: (index + 1 < total).then(|| format!("t{}", index + 1)),
                // A server that reads later pages elsewhere would say
                // so; the listing is of its first page's revision.
                revision: Some(Revision::new(40 + index as u64)),
            });
            Box::pin(async move { page })
        });
        (listing, asked)
    }

    #[tokio::test]
    async fn a_listing_is_of_the_revision_of_its_first_page() {
        let (mut listing, _) = scripted(vec![Ok(vec![1, 2]), Ok(vec![3])]);
        assert_eq!(listing.revision(), None, "nothing is read yet");
        assert_eq!(listing.next_page().await.unwrap(), Some(vec![1, 2]));
        assert_eq!(listing.revision(), Some(Revision::new(40)));
        assert_eq!(listing.next_page().await.unwrap(), Some(vec![3]));
        assert_eq!(listing.revision(), Some(Revision::new(40)));
    }

    fn tokens(asked: &Asked) -> Vec<Option<String>> {
        asked
            .lock()
            .unwrap()
            .iter()
            .map(|query| query.token.clone())
            .collect()
    }

    #[tokio::test]
    async fn the_tokens_are_followed_to_the_end() {
        let (mut listing, asked) = scripted(vec![Ok(vec![1, 2, 3]), Ok(vec![4, 5]), Ok(vec![6])]);
        assert!(!listing.is_done());
        let mut items = Vec::new();
        while let Some(item) = listing.next().await {
            items.push(item.unwrap());
        }
        assert_eq!(items, [1, 2, 3, 4, 5, 6]);
        assert_eq!(
            tokens(&asked),
            [None, Some("t1".to_owned()), Some("t2".to_owned())]
        );
        assert_eq!(listing.pages_fetched(), 3);
        // At its end it stays there, and asks no more.
        assert!(listing.is_done());
        assert!(listing.next().await.is_none());
        assert_eq!(listing.next_page().await, Ok(None));
        assert_eq!(asked.lock().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn a_short_or_empty_page_is_not_the_end() {
        let (listing, asked) = scripted(vec![
            Ok(vec![]),
            Ok(vec![1]),
            Ok(vec![]),
            Ok(vec![]),
            Ok(vec![2, 3]),
            Ok(vec![]),
        ]);
        assert_eq!(listing.collect_all(usize::MAX).await, Ok(vec![1, 2, 3]));
        assert_eq!(asked.lock().unwrap().len(), 6);
        // A list of nothing at all.
        let (listing, asked) = scripted(vec![Ok(vec![])]);
        assert_eq!(listing.collect_all(10).await, Ok(vec![]));
        assert_eq!(asked.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn an_empty_token_is_no_token() {
        let mut calls = 0;
        let mut listing = Pages::new(move |_| {
            calls += 1;
            assert_eq!(calls, 1, "asked again after the last page");
            Box::pin(async {
                Ok(Page {
                    items: vec![7],
                    next_token: Some(String::new()),
                    revision: None,
                })
            })
        });
        assert_eq!(listing.next().await, Some(Ok(7)));
        assert_eq!(listing.next().await, None);
    }

    #[tokio::test]
    async fn the_page_size_goes_with_every_page() {
        let (listing, asked) = scripted(vec![Ok(vec![1]), Ok(vec![2])]);
        listing.page_size(25).collect_all(10).await.unwrap();
        let sizes: Vec<u32> = asked
            .lock()
            .unwrap()
            .iter()
            .map(|query| query.page_size)
            .collect();
        assert_eq!(sizes, [25, 25]);
        let (listing, asked) = scripted(vec![Ok(vec![1])]);
        listing.collect_all(10).await.unwrap();
        assert_eq!(asked.lock().unwrap()[0].page_size, 0);
    }

    #[tokio::test]
    async fn collect_all_stops_at_its_limit_and_asks_for_no_more_than_it_needs() {
        let pages = || vec![Ok(vec![1, 2, 3]), Ok(vec![4, 5, 6]), Ok(vec![7, 8, 9])];
        for (limit, expected, fetched) in [
            (0, vec![], 0),
            (1, vec![1], 1),
            (3, vec![1, 2, 3], 1),
            (4, vec![1, 2, 3, 4], 2),
            (9, (1..=9).collect(), 3),
            (100, (1..=9).collect::<Vec<u32>>(), 3),
        ] {
            let (listing, asked) = scripted(pages());
            assert_eq!(
                listing.collect_all(limit).await,
                Ok(expected),
                "limit {limit}"
            );
            assert_eq!(asked.lock().unwrap().len(), fetched, "limit {limit}");
        }
    }

    #[tokio::test]
    async fn pages_come_whole() {
        let (mut listing, _) = scripted(vec![Ok(vec![1, 2, 3]), Ok(vec![]), Ok(vec![4])]);
        // An item taken, and then the rest of its page.
        assert_eq!(listing.next().await, Some(Ok(1)));
        assert_eq!(listing.next_page().await, Ok(Some(vec![2, 3])));
        assert_eq!(listing.next_page().await, Ok(Some(vec![])));
        assert_eq!(listing.next_page().await, Ok(Some(vec![4])));
        assert_eq!(listing.next_page().await, Ok(None));
    }

    #[tokio::test]
    async fn an_error_ends_the_listing() {
        let expired = ClientError::FailedPrecondition {
            message: "page token expired; restart listing".into(),
            reasons: Vec::new(),
        };
        let (mut listing, asked) =
            scripted(vec![Ok(vec![1, 2]), Err(expired.clone()), Ok(vec![3])]);
        assert_eq!(listing.next().await, Some(Ok(1)));
        assert_eq!(listing.next().await, Some(Ok(2)));
        assert_eq!(listing.next().await, Some(Err(expired.clone())));
        assert_eq!(listing.next().await, None);
        assert!(listing.is_done());
        assert_eq!(asked.lock().unwrap().len(), 2);

        let (listing, _) = scripted(vec![Ok(vec![1, 2]), Err(expired.clone()), Ok(vec![3])]);
        assert_eq!(listing.collect_all(10).await, Err(expired.clone()));
        // Within the limit, the page that fails is never asked for.
        let (listing, _) = scripted(vec![Ok(vec![1, 2]), Err(expired.clone())]);
        assert_eq!(listing.collect_all(2).await, Ok(vec![1, 2]));
        let (mut listing, _) = scripted(vec![Err(expired.clone())]);
        assert_eq!(listing.next_page().await, Err(expired));
        assert_eq!(listing.next_page().await, Ok(None));
    }

    #[tokio::test]
    async fn a_listing_is_a_stream() {
        let (listing, _) = scripted(vec![Ok(vec![1, 2]), Ok(vec![]), Ok(vec![3])]);
        let items: Vec<Result<u32, ClientError>> = listing.into_stream().collect().await;
        assert_eq!(items, [Ok(1), Ok(2), Ok(3)]);
        let gone = ClientError::Unavailable("gone".into());
        let (listing, _) = scripted(vec![Ok(vec![1]), Err(gone.clone()), Ok(vec![2])]);
        let items: Vec<Result<u32, ClientError>> = listing.into_stream().collect().await;
        assert_eq!(items, [Ok(1), Err(gone)]);
    }

    #[tokio::test]
    async fn a_long_listing_is_whole_and_in_order() {
        // 1 000 pages of every size from nothing to nine.
        let pages: Vec<Vec<u32>> = (0..1_000_u32)
            .scan(0_u32, |next, page| {
                let size = (page * 7 + 3) % 10;
                let items: Vec<u32> = (*next..*next + size).collect();
                *next += size;
                Some(items)
            })
            .collect();
        let expected: Vec<u32> = pages.iter().flatten().copied().collect();
        let (listing, asked) = scripted(pages.into_iter().map(Ok).collect());
        assert_eq!(listing.collect_all(usize::MAX).await, Ok(expected));
        assert_eq!(asked.lock().unwrap().len(), 1_000);
    }
}
