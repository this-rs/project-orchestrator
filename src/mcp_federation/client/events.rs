//! A stream of events (`text/event-stream`), read as it comes: a server keeps it open, so its end is not waited for.

use anyhow::{Context, Result};
use std::collections::VecDeque;

/// One event: its name, `message` when it gives none, and what it says.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Event {
    pub(super) name: String,
    pub(super) data: String,
}

/// Cuts what arrives into events. The pieces are those of the network: they stop anywhere, even inside a letter.
#[derive(Debug, Default)]
pub(super) struct Cut {
    line: Vec<u8>,
    name: String,
    data: Option<String>,
}

impl Cut {
    pub(super) fn push(&mut self, bytes: &[u8], into: &mut impl Extend<Event>) {
        for piece in bytes.split_inclusive(|byte| *byte == b'\n') {
            self.line.extend_from_slice(piece);
            if piece.ends_with(b"\n") {
                into.extend(self.end_of_line());
            }
        }
    }

    fn end_of_line(&mut self) -> Option<Event> {
        let line = std::mem::take(&mut self.line);
        let line = String::from_utf8_lossy(&line);
        let line = line.trim_end_matches(['\n', '\r']);
        if line.is_empty() {
            let name = std::mem::take(&mut self.name);
            let data = self.data.take()?;
            let name = if name.is_empty() {
                "message".to_string()
            } else {
                name
            };
            return Some(Event { name, data });
        }
        let (field, value) = line.split_once(':').unwrap_or((line, ""));
        let value = value.strip_prefix(' ').unwrap_or(value);
        match field {
            "event" => self.name = value.to_string(),
            "data" => match &mut self.data {
                Some(data) => {
                    data.push('\n');
                    data.push_str(value);
                }
                None => self.data = Some(value.to_string()),
            },
            _ => {}
        }
        None
    }
}

/// The events of an answer of the network.
#[derive(Debug)]
pub(super) struct Events {
    from: reqwest::Response,
    cut: Cut,
    ready: VecDeque<Event>,
}

impl Events {
    pub(super) fn of(from: reqwest::Response) -> Self {
        Self {
            from,
            cut: Cut::default(),
            ready: VecDeque::new(),
        }
    }

    /// The next one, or nothing once the stream is closed.
    pub(super) async fn next(&mut self) -> Result<Option<Event>> {
        loop {
            if let Some(event) = self.ready.pop_front() {
                return Ok(Some(event));
            }
            let piece = self.from.chunk().await.context("the stream was cut")?;
            match piece {
                Some(piece) => self.cut.push(&piece, &mut self.ready),
                None => {
                    // The last one may lack the empty line that ends it.
                    self.cut.push(b"\n\n", &mut self.ready);
                    return Ok(self.ready.pop_front());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    #[test]
    fn the_events_are_the_same_wherever_the_network_cuts() {
        let said = "event: endpoint\r\ndata: /messages?session=é\r\n\r\n: still here\n\ndata:{\ndata: }\nid: 3\n\n";
        let whole = [
            Event {
                name: "endpoint".into(),
                data: "/messages?session=é".into(),
            },
            Event {
                name: "message".into(),
                data: "{\n}".into(),
            },
        ];
        for size in 1..=said.len() {
            let (mut cut, mut events) = (Cut::default(), Vec::new());
            for piece in said.as_bytes().chunks(size) {
                cut.push(piece, &mut events);
            }
            assert_eq!(events, whole, "in pieces of {size}");
        }
    }
}
