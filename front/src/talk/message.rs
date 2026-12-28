//! What a person said, and what they said it with: the server writes the files and the things that a message names at its
//! end, in two blocks. Who reads it sees neither.

use po_contract::conversations::Point;
use serde::Deserialize;
use serde::de::DeserializeOwned;

/// A document that was sent with a message.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct File {
    pub id: String,
    #[serde(default)]
    pub filename: String,
    #[serde(default)]
    pub mime_type: String,
    #[serde(default)]
    pub size_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Message {
    pub text: String,
    pub files: Vec<File>,
    pub points: Vec<Point>,
}

/// The last block of a text, when it is one: what cannot be read stays in the text.
fn block<T: DeserializeOwned>(said: &str, name: &str) -> Option<(usize, Vec<T>)> {
    let (open, close) = (format!("\n\n<{name}>"), format!("</{name}>"));
    let from = said.rfind(&open)?;
    let inside = said[from + open.len()..].strip_suffix(&close)?;
    Some((from, serde_json::from_str(inside).ok()?))
}

impl Message {
    pub fn of(said: &str) -> Self {
        let mut text = said;
        // The files are written last.
        let files = block(text, "po-attachments").map(|(end, files)| {
            text = &text[..end];
            files
        });
        let points = block(text, "po-refs").map(|(end, points)| {
            text = &text[..end];
            points
        });
        Self {
            text: text.to_string(),
            files: files.unwrap_or_default(),
            points: points.unwrap_or_default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_goes_with_a_message_is_not_read_as_its_words() {
        let said = "Look at #plan:1\n\n<po-refs>[{\"kind\":\"plan\",\"id\":\"1\"}]</po-refs>\n\n<po-attachments>[{\"id\":\"f\",\"filename\":\"a.pdf\",\"mime_type\":\"x\",\"size_bytes\":3}]</po-attachments>";
        let it = Message::of(said);
        assert_eq!(it.text, "Look at #plan:1");
        assert_eq!(it.files[0].filename, "a.pdf");
        assert_eq!(
            (it.files[0].mime_type.as_str(), it.files[0].size_bytes),
            ("x", Some(3))
        );
        assert_eq!(
            (it.points[0].kind.as_str(), it.points[0].id.as_str()),
            ("plan", "1")
        );
        // What was typed by hand, or cannot be read, is what was said.
        for odd in [
            "plain",
            "a\n\n<po-refs>[oops</po-refs>",
            "a\n\n<po-refs>[]</po-refs> and more",
        ] {
            assert_eq!(Message::of(odd).text, odd);
        }
    }
}
