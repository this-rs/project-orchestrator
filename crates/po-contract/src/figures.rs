//! The diagrams that a text describes, which the server draws: what does it weighs more than all the screens.

use serde::{Deserialize, Serialize};

/// `POST /api/figures`: a diagram, in the language of Mermaid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Drawing<T = String> {
    pub text: T,
}

/// Its picture, in the colours of the screens. It holds no script, no link, and nothing that is elsewhere; it is still what
/// somebody else's text became: it is shown as an image, and never put in a page.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Figure {
    pub svg: String,
    pub width: f64,
    pub height: f64,
}
