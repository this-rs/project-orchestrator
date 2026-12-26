//! The tickets of the sockets: what stands for the cookie of the screens where it is not sent.
//!
//! The web views of macOS and iOS leave it out when they open a WebSocket. `POST /auth/ws-ticket`, which receives it, gives a
//! ticket that says who opens the next socket: once, and within 30 seconds.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use tokio::time::Instant;
use uuid::Uuid;

use super::jwt::Claims;

const LASTS: Duration = Duration::from_secs(30);

/// Those that were given and not used yet, in the memory of this server.
#[derive(Default)]
pub struct Tickets(Mutex<HashMap<String, (Claims, Instant)>>);

impl Tickets {
    /// A ticket for them. Those that nobody used in time leave by the way.
    pub fn give(&self, who: Claims) -> String {
        let ticket = Uuid::new_v4().to_string();
        let mut given = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        given.retain(|_, (_, since)| since.elapsed() <= LASTS);
        given.insert(ticket.clone(), (who, Instant::now()));
        ticket
    }

    /// Who it says, once.
    pub fn take(&self, ticket: &str) -> Option<Claims> {
        let mut given = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let (who, since) = given.remove(ticket)?;
        (since.elapsed() <= LASTS).then_some(who)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn a_ticket_is_good_once_and_not_for_long() {
        let tickets = Tickets::default();
        let ticket = tickets.give(Claims::anonymous());
        assert!(tickets.take("another").is_none());
        let who = tickets.take(&ticket).unwrap();
        assert_eq!(who.email, Claims::anonymous().email);
        assert!(tickets.take(&ticket).is_none());

        let late = tickets.give(Claims::anonymous());
        tokio::time::advance(LASTS + Duration::from_millis(1)).await;
        assert!(tickets.take(&late).is_none());
        // One that nobody ever used does not stay either.
        tickets.give(Claims::anonymous());
        tokio::time::advance(LASTS + Duration::from_millis(1)).await;
        tickets.give(Claims::anonymous());
        assert_eq!(tickets.0.lock().unwrap().len(), 1);
    }
}
