//! The diagrams that a text describes, drawn as pictures.
//!
//! The text is somebody else's: an agent's, a document's. It chooses what is drawn, and nothing else: neither the colours, nor
//! a font, nor HTML, nor where a press leads. What it asks for has a size, a number of links and a time.

use std::time::Duration;

use merman::{
    MermaidEngine, OperationControl, ParseOptions, RenderOutput, RenderRequest, Renderer,
    SourcePresentationConfig, SvgRequest,
};
use serde_json::{json, Value};

/// A longer text is not read: Mermaid stops there too.
pub const MOST: usize = 50_000;
/// It is a picture for somebody who waits.
const PATIENCE: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, PartialEq)]
pub struct Figure {
    pub svg: String,
    pub width: f64,
    pub height: f64,
}

/// The picture of a diagram, in the colours of the screens; or why there is none, for whoever wrote it.
pub fn draw(text: &str) -> Result<Figure, String> {
    if text.trim().is_empty() {
        return Err("the diagram is empty".into());
    }
    if text.chars().count() > MOST {
        return Err(format!("the diagram is longer than {MOST} characters"));
    }
    let engine =
        MermaidEngine::new().with_site_config(SourcePresentationConfig::from_value(look()));
    let renderer = Renderer::new()
        .with_presentation_engine(engine)
        .with_parse_options(ParseOptions::strict());
    let control = OperationControl::new().with_deadline(PATIENCE);
    let drawn = renderer.render(RenderRequest::svg(text, control, SvgRequest::default()));
    let svg = match drawn {
        Ok(RenderOutput::Svg(Some(it))) => without_links(it.svg()),
        Ok(_) => return Err("this is no diagram that Mermaid knows".into()),
        Err(why) => return Err(why.to_string()),
    };
    let (width, height) = size(&svg).ok_or("the picture has no size")?;
    Ok(Figure { svg, width, height })
}

/// A box that leads somewhere is a box. What is written in the picture is escaped: `<a ` is a tag, and never a word.
fn without_links(svg: &str) -> String {
    let svg = svg.replace("</a>", "</g>").replace("<a>", "<g>");
    let mut parts = svg.split("<a ");
    let mut out = parts.next().unwrap_or_default().to_string();
    for part in parts {
        let (tag, rest) = part.split_once('>').unwrap_or((part, ""));
        let kept = tag.split_inclusive("\" ");
        let kept = kept.filter(|it| !it.contains("href=") && !it.starts_with("target="));
        out.push_str("<g ");
        out.extend(kept);
        out.push('>');
        out.push_str(rest);
    }
    out
}

/// That of what it shows, whatever the picture says of itself.
fn size(svg: &str) -> Option<(f64, f64)> {
    let (_, view) = svg.split_once("viewBox=\"")?;
    let mut all = view.split('"').next()?.split_whitespace().skip(2);
    let mut next = || {
        let it = all.next()?.parse::<f64>().ok()?;
        Some(it).filter(|it| it.is_finite() && *it > 0.0)
    };
    Some((next()?, next()?))
}

const FONT: &str = "Inter, ui-sans-serif, system-ui, sans-serif";

/// Indigo first, then those that say how something stands.
const SERIES: [&str; 8] = [
    "#6366f1", "#38bdf8", "#34d399", "#f59e0b", "#f472b6", "#a78bfa", "#2dd4bf", "#fb923c",
];

/// The colours of `styles/po.css`, and what each of them paints, in the words of Mermaid: a picture reads no variable of the
/// page.
const PAINTS: [(&str, &[&str]); 12] = [
    // --po-card
    (
        "#14161d",
        &[
            "background",
            "tertiaryColor",
            "clusterBkg",
            "edgeLabelBackground",
            "altSectionBkgColor",
            "pieStrokeColor",
        ],
    ),
    // --po-over
    (
        "#1e2130",
        &["primaryColor", "mainBkg", "actorBkg", "sectionBkgColor2"],
    ),
    // --vw-surface-3
    (
        "#262a38",
        &[
            "secondaryColor",
            "labelBoxBkgColor",
            "activationBkgColor",
            "sectionBkgColor",
            "gridColor",
        ],
    ),
    // --po-ink
    (
        "#f1f3f8",
        &[
            "primaryTextColor",
            "secondaryTextColor",
            "tertiaryTextColor",
            "nodeTextColor",
            "textColor",
            "titleColor",
            "noteTextColor",
            "actorTextColor",
            "signalTextColor",
            "labelTextColor",
            "loopTextColor",
            "taskTextLightColor",
            "taskTextOutsideColor",
            "taskTextDarkColor",
            "pieTitleTextColor",
            "pieLegendTextColor",
            "errorTextColor",
        ],
    ),
    // --po-ink-3
    (
        "#959cad",
        &[
            "secondaryBorderColor",
            "lineColor",
            "actorLineColor",
            "signalColor",
            "doneTaskBorderColor",
        ],
    ),
    // --po-edge
    (
        "#6d7486",
        &[
            "tertiaryBorderColor",
            "clusterBorder",
            "pieOuterStrokeColor",
        ],
    ),
    // --po-accent
    (
        "#818cf8",
        &[
            "primaryBorderColor",
            "nodeBorder",
            "actorBorder",
            "labelBoxBorderColor",
            "activationBorderColor",
            "taskBorderColor",
            "activeTaskBorderColor",
        ],
    ),
    // --po-warning
    ("#fbbf24", &["noteBorderColor", "todayLineColor"]),
    ("#2a2a1f", &["noteBkgColor"]),
    // --po-danger
    (
        "#f87171",
        &["critBkgColor", "critBorderColor", "errorBkgColor"],
    ),
    ("#166534", &["doneTaskBkgColor"]),
    ("#ffffff", &["taskTextColor", "pieSectionTextColor"]),
];

fn look() -> Value {
    let mut paints = json!({
        "darkMode": true, "fontFamily": FONT, "fontSize": "13px",
        "taskBkgColor": SERIES[0], "activeTaskBkgColor": SERIES[1],
    });
    for (colour, names) in PAINTS {
        for name in names {
            paints[*name] = json!(colour);
        }
    }
    for (rank, colour) in SERIES.iter().enumerate() {
        paints[format!("pie{}", rank + 1)] = json!(colour);
        for name in ["git", "cScale", "fillType"] {
            paints[format!("{name}{rank}")] = json!(colour);
        }
    }
    json!({
        "theme": "base", "themeVariables": paints, "fontFamily": FONT,
        "securityLevel": "strict", "htmlLabels": false, "flowchart": {"htmlLabels": false},
        "maxTextSize": MOST, "maxEdges": 500,
        "secure": [
            "secure", "securityLevel", "startOnLoad", "maxTextSize", "maxEdges", "theme", "themeVariables", "themeCSS",
            "darkMode", "fontFamily", "altFontFamily", "htmlLabels",
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_kind_of_diagram_is_drawn() {
        for text in [
            "flowchart LR\n A[Requête] --> B{Connecté ?}\n B -- \"oui (déjà)\" --> C[\"une<br/>page\"]\n B -.->|non| D[(Base)]",
            "graph TD\n subgraph Serveur\n A --> B\n end",
            "sequenceDiagram\n participant C as Chat\n C->>P: message\n P-->>C: flux\n Note over C,P: une prise",
            "classDiagram\n class Plan{\n +String titre\n +taches()\n }\n Plan \"1\" --> \"*\" Tache",
            "stateDiagram-v2\n [*] --> Attente\n Attente --> [*]: fini",
            "erDiagram\n PROJET ||--o{ PLAN : porte",
            "gantt\n title Lots\n dateFormat YYYY-MM-DD\n section Chat\n Lire :a1, 2026-12-27, 2d",
            "pie title Temps\n \"Lire\" : 40\n \"Écrire\" : 60",
            "mindmap\n root((PO))\n  Chat\n  Plans",
            "gitGraph\n commit\n branch b\n commit",
            "timeline\n title T\n 2026 : a : b",
            "quadrantChart\n x-axis Peu --> Beaucoup\n y-axis Lent --> Vite\n A: [0.3, 0.6]",
            "%% un commentaire ; avec un point-virgule\nflowchart LR\n A --> B",
        ] {
            let it = draw(text).unwrap_or_else(|why| panic!("{text}: {why}"));
            assert!(it.svg.starts_with("<svg") && it.width > 1.0 && it.height > 1.0, "{text}");
        }
    }

    #[test]
    fn the_text_chooses_what_is_drawn_and_nothing_else() {
        let text = "%%{init: {\"theme\": \"forest\", \"securityLevel\": \"loose\", \"themeCSS\": \"*{fill:url(https://a.b/x)}\", \
                    \"htmlLabels\": true}}%%\nflowchart LR\n A[\"<img src='https://a.b/y' onerror='alert(1)'>\"] --> B[\"<script>alert(1)</script>\"]\n \
                    click A \"javascript:alert(1)\"\n click B href \"https://a.b/z\"";
        let it = draw(text).unwrap();
        for no in [
            "<script",
            "<img",
            "<foreignObject",
            "<a ",
            "href=\"http",
            "javascript:",
            "url(http",
        ] {
            assert!(!it.svg.contains(no), "{no}: {}", it.svg);
        }
        // What was written is there, as a text.
        assert!(it.svg.contains("&lt;script&gt;"));
        assert_eq!(
            it.svg.matches("<g").count(),
            it.svg.matches("</g>").count() + it.svg.matches("<g class=\"clusters\"/>").count()
        );
        assert!(
            it.svg.contains("#1e2130"),
            "the colours are those of the screens"
        );
    }

    #[test]
    fn what_is_no_diagram_says_why() {
        for text in [
            "",
            "  ",
            "bonjour",
            "flowchart LR\n A[",
            &"flowchart LR\n".repeat(4_000),
        ] {
            let why = draw(text).unwrap_err();
            assert!(!why.is_empty(), "{text}");
        }
    }
}
