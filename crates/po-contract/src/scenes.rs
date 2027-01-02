//! A 3D scene as a picture, for whoever wrote it to see it before anybody else does. The screens draw it themselves.

use serde::{Deserialize, Serialize};

/// `POST /api/scenes/picture`: the body of an `iso-scene` block, and from where it is looked at.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Looked {
    pub scene: String,
    /// How far one goes round it, and over it, in degrees: nothing, from where a person sees it first.
    #[serde(default)]
    pub around: f64,
    #[serde(default)]
    pub over: f64,
    /// Which one of its moments, from 0, when it has several.
    #[serde(default)]
    pub moment: usize,
}

/// What a person sees first, once all is built. Each name has a number in the picture.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Seen {
    /// A PNG, in base64.
    pub png: String,
    pub width: usize,
    pub height: usize,
    /// What the numbers name, from 1.
    pub names: Vec<String>,
    /// How many have no number: another name took the place, or there are too many.
    pub unnamed: usize,
    /// What is behind the others, or too small to be seen from there.
    pub unseen: Vec<String>,
}
