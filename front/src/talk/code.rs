//! Code, in colours: what is a word of the language, a text, a number, a remark. It reads a text once, from its first letter
//! to its last, and gives all of it back: what it does not know is only not coloured.

use std::fmt::Write;

/// What a part of a code is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Plain,
    Keyword,
    Type,
    Function,
    Text,
    Number,
    Remark,
    /// A key, an attribute, an option.
    Name,
    /// `+`, `-` and `@@` of a difference.
    Added,
    Removed,
    Place,
}

impl Kind {
    pub fn class(self) -> &'static str {
        match self {
            Self::Plain => "",
            Self::Keyword => "po-c-word",
            Self::Type => "po-c-type",
            Self::Function => "po-c-call",
            Self::Text => "po-c-text",
            Self::Number => "po-c-number",
            Self::Remark => "po-c-remark",
            Self::Name => "po-c-name",
            Self::Added => "po-c-added",
            Self::Removed => "po-c-removed",
            Self::Place => "po-c-place",
        }
    }
}

/// How a language is written.
struct Rules {
    words: &'static [&'static str],
    types: &'static [&'static str],
    /// To the end of the line.
    remarks: &'static [&'static str],
    /// From the one to the other.
    around: &'static [(&'static str, &'static str)],
    quotes: &'static [char],
    /// These quotes go over the lines.
    long_quotes: &'static [&'static str],
    /// `Name` is a type where the language writes them so.
    capital_is_type: bool,
    /// A word before `:` or `=` is a key.
    keys: bool,
    /// Its words are the same in capitals.
    any_case: bool,
}

const NOTHING: Rules = Rules {
    words: &[],
    types: &[],
    remarks: &[],
    around: &[],
    quotes: &[],
    long_quotes: &[],
    capital_is_type: false,
    keys: false,
    any_case: false,
};

const C_LIKE: Rules = Rules {
    remarks: &["//"],
    around: &[("/*", "*/")],
    quotes: &['"', '\''],
    capital_is_type: true,
    ..NOTHING
};

const RUST: Rules = Rules {
    words: &[
        "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum",
        "extern", "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move",
        "mut", "pub", "ref", "return", "self", "Self", "static", "struct", "super", "trait",
        "true", "type", "union", "unsafe", "use", "where", "while", "yield",
    ],
    types: &[
        "bool", "char", "f32", "f64", "i8", "i16", "i32", "i64", "i128", "isize", "str", "u8",
        "u16", "u32", "u64", "u128", "usize",
    ],
    quotes: &['"'],
    long_quotes: &["\""],
    ..C_LIKE
};

const SCRIPT: Rules = Rules {
    words: &[
        "abstract",
        "as",
        "async",
        "await",
        "break",
        "case",
        "catch",
        "class",
        "const",
        "continue",
        "declare",
        "default",
        "delete",
        "do",
        "else",
        "enum",
        "export",
        "extends",
        "false",
        "finally",
        "for",
        "from",
        "function",
        "get",
        "if",
        "implements",
        "import",
        "in",
        "instanceof",
        "interface",
        "keyof",
        "let",
        "namespace",
        "new",
        "null",
        "of",
        "private",
        "protected",
        "public",
        "readonly",
        "return",
        "satisfies",
        "set",
        "static",
        "super",
        "switch",
        "this",
        "throw",
        "true",
        "try",
        "type",
        "typeof",
        "undefined",
        "var",
        "void",
        "while",
        "with",
        "yield",
    ],
    types: &[
        "any", "bigint", "boolean", "never", "number", "object", "string", "symbol", "unknown",
    ],
    quotes: &['"', '\'', '`'],
    long_quotes: &["`"],
    ..C_LIKE
};

const PYTHON: Rules = Rules {
    words: &[
        "and", "as", "assert", "async", "await", "break", "case", "class", "continue", "def",
        "del", "elif", "else", "except", "False", "finally", "for", "from", "global", "if",
        "import", "in", "is", "lambda", "match", "None", "nonlocal", "not", "or", "pass", "raise",
        "return", "self", "True", "try", "while", "with", "yield",
    ],
    types: &[
        "bool", "bytes", "dict", "float", "int", "list", "set", "str", "tuple",
    ],
    remarks: &["#"],
    quotes: &['"', '\''],
    long_quotes: &["\"\"\"", "'''"],
    capital_is_type: true,
    ..NOTHING
};

const GO: Rules = Rules {
    words: &[
        "break",
        "case",
        "chan",
        "const",
        "continue",
        "default",
        "defer",
        "else",
        "fallthrough",
        "false",
        "for",
        "func",
        "go",
        "goto",
        "if",
        "import",
        "interface",
        "iota",
        "map",
        "nil",
        "package",
        "range",
        "return",
        "select",
        "struct",
        "switch",
        "true",
        "type",
        "var",
    ],
    types: &[
        "any", "bool", "byte", "error", "float32", "float64", "int", "int8", "int16", "int32",
        "int64", "rune", "string", "uint", "uint8", "uint16", "uint32", "uint64", "uintptr",
    ],
    quotes: &['"', '\'', '`'],
    long_quotes: &["`"],
    ..C_LIKE
};

/// C, C++, C#, Java, Kotlin, Scala, Swift, Dart, PHP, Zig: what they share, and what each has.
const C_FAMILY: Rules = Rules {
    words: &[
        "abstract",
        "alignas",
        "as",
        "async",
        "auto",
        "await",
        "break",
        "case",
        "catch",
        "class",
        "comptime",
        "const",
        "constexpr",
        "continue",
        "data",
        "def",
        "default",
        "defer",
        "delete",
        "do",
        "echo",
        "else",
        "enum",
        "explicit",
        "export",
        "extends",
        "extension",
        "extern",
        "false",
        "final",
        "finally",
        "fn",
        "for",
        "foreach",
        "friend",
        "fun",
        "func",
        "function",
        "goto",
        "guard",
        "if",
        "implements",
        "import",
        "in",
        "inline",
        "instanceof",
        "interface",
        "internal",
        "is",
        "let",
        "match",
        "mutable",
        "namespace",
        "new",
        "nil",
        "noexcept",
        "null",
        "nullptr",
        "object",
        "operator",
        "override",
        "package",
        "private",
        "protected",
        "protocol",
        "pub",
        "public",
        "readonly",
        "record",
        "return",
        "sealed",
        "self",
        "sizeof",
        "static",
        "struct",
        "super",
        "switch",
        "template",
        "this",
        "throw",
        "throws",
        "trait",
        "true",
        "try",
        "typedef",
        "typename",
        "union",
        "unsafe",
        "using",
        "val",
        "var",
        "virtual",
        "volatile",
        "when",
        "where",
        "while",
        "with",
        "yield",
    ],
    types: &[
        "bool", "boolean", "byte", "char", "double", "float", "int", "long", "short", "signed",
        "size_t", "string", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t",
        "int32_t", "int64_t", "unsigned", "void",
    ],
    ..C_LIKE
};

const RUBY: Rules = Rules {
    words: &[
        "alias", "and", "begin", "break", "case", "class", "def", "do", "else", "elsif", "end",
        "ensure", "false", "for", "if", "in", "module", "next", "nil", "not", "or", "require",
        "rescue", "return", "self", "super", "then", "true", "unless", "until", "when", "while",
        "yield",
    ],
    remarks: &["#"],
    quotes: &['"', '\''],
    capital_is_type: true,
    ..NOTHING
};

const SHELL: Rules = Rules {
    words: &[
        "case", "cd", "do", "done", "echo", "elif", "else", "esac", "eval", "exec", "exit",
        "export", "fi", "for", "function", "if", "in", "local", "return", "set", "shift", "source",
        "sudo", "then", "trap", "unset", "until", "while",
    ],
    remarks: &["#"],
    quotes: &['"', '\''],
    long_quotes: &["\"", "'"],
    ..NOTHING
};

const SQL: Rules = Rules {
    words: &[
        "add",
        "all",
        "alter",
        "and",
        "as",
        "asc",
        "begin",
        "between",
        "by",
        "call",
        "case",
        "commit",
        "constraint",
        "create",
        "cross",
        "default",
        "delete",
        "desc",
        "detach",
        "distinct",
        "drop",
        "else",
        "end",
        "exists",
        "foreign",
        "from",
        "full",
        "group",
        "having",
        "if",
        "in",
        "index",
        "inner",
        "insert",
        "into",
        "is",
        "join",
        "key",
        "left",
        "like",
        "limit",
        "match",
        "merge",
        "not",
        "null",
        "offset",
        "on",
        "optional",
        "or",
        "order",
        "outer",
        "primary",
        "references",
        "remove",
        "return",
        "returning",
        "right",
        "rollback",
        "select",
        "set",
        "table",
        "then",
        "union",
        "unique",
        "unwind",
        "update",
        "using",
        "values",
        "view",
        "when",
        "where",
        "with",
    ],
    types: &[
        "bigint",
        "boolean",
        "date",
        "integer",
        "int",
        "json",
        "jsonb",
        "numeric",
        "serial",
        "text",
        "timestamp",
        "uuid",
        "varchar",
    ],
    remarks: &["--", "//"],
    around: &[("/*", "*/")],
    quotes: &['\'', '"'],
    any_case: true,
    ..NOTHING
};

const JSON: Rules = Rules {
    words: &["false", "null", "true"],
    remarks: &["//"],
    quotes: &['"'],
    keys: true,
    ..NOTHING
};

const SETTINGS: Rules = Rules {
    words: &["false", "no", "null", "off", "on", "true", "yes"],
    remarks: &["#"],
    quotes: &['"', '\''],
    long_quotes: &["\"\"\"", "'''"],
    keys: true,
    ..NOTHING
};

const TERRAFORM: Rules = Rules {
    words: &[
        "data",
        "false",
        "for",
        "if",
        "in",
        "locals",
        "module",
        "null",
        "output",
        "provider",
        "resource",
        "terraform",
        "true",
        "variable",
    ],
    remarks: &["#", "//"],
    around: &[("/*", "*/")],
    quotes: &['"'],
    keys: true,
    ..NOTHING
};

const STYLE: Rules = Rules {
    words: &["important", "inherit", "initial", "none", "unset", "auto"],
    remarks: &[],
    around: &[("/*", "*/")],
    quotes: &['"', '\''],
    keys: true,
    ..NOTHING
};

const DOCKER: Rules = Rules {
    words: &[
        "add",
        "arg",
        "as",
        "cmd",
        "copy",
        "entrypoint",
        "env",
        "expose",
        "from",
        "healthcheck",
        "label",
        "run",
        "shell",
        "user",
        "volume",
        "workdir",
    ],
    remarks: &["#"],
    quotes: &['"', '\''],
    any_case: true,
    ..NOTHING
};

const DIAGRAM: Rules = Rules {
    words: &[
        "activate",
        "actor",
        "alt",
        "class",
        "classDef",
        "classDiagram",
        "deactivate",
        "else",
        "end",
        "erDiagram",
        "flowchart",
        "gantt",
        "graph",
        "loop",
        "mindmap",
        "note",
        "opt",
        "par",
        "participant",
        "pie",
        "section",
        "sequenceDiagram",
        "stateDiagram",
        "style",
        "subgraph",
        "timeline",
        "title",
    ],
    remarks: &["%%"],
    quotes: &['"'],
    ..NOTHING
};

enum How {
    Rules(&'static Rules),
    Tags,
    Difference,
    Markdown,
    Unknown,
}

fn how(language: &str) -> How {
    let rules = match language {
        "rust" | "rs" => &RUST,
        "typescript" | "ts" | "tsx" | "mts" | "cts" | "javascript" | "js" | "jsx" | "mjs"
        | "cjs" | "svelte" | "vue" => &SCRIPT,
        "python" | "py" | "pyi" => &PYTHON,
        "go" | "golang" => &GO,
        "c" | "h" | "cpp" | "c++" | "cc" | "cxx" | "hpp" | "hxx" | "cs" | "csharp" | "c#"
        | "java" | "kotlin" | "kt" | "kts" | "scala" | "swift" | "dart" | "php" | "zig"
        | "objc" | "glsl" | "wgsl" => &C_FAMILY,
        "ruby" | "rb" => &RUBY,
        "bash" | "sh" | "zsh" | "shell" | "console" | "fish" => &SHELL,
        "sql" | "cypher" | "gql" | "graphql" => &SQL,
        "json" | "jsonc" | "json5" | "jsonl" => &JSON,
        "toml" | "yaml" | "yml" | "ini" | "conf" | "env" | "properties" => &SETTINGS,
        "hcl" | "tf" | "tfvars" | "terraform" => &TERRAFORM,
        "css" | "scss" | "less" => &STYLE,
        "dockerfile" | "docker" => &DOCKER,
        "mermaid" | "mmd" => &DIAGRAM,
        "html" | "xml" | "svg" | "htm" | "plist" => return How::Tags,
        "diff" | "patch" => return How::Difference,
        "markdown" | "md" | "mdx" => return How::Markdown,
        _ => return How::Unknown,
    };
    How::Rules(rules)
}

/// The language of a file, by its name.
pub fn language_of(path: &str) -> &str {
    let name = path.rsplit('/').next().unwrap_or(path);
    match name {
        "Dockerfile" => "dockerfile",
        "Makefile" | "Justfile" | "justfile" => "sh",
        _ => name.rsplit_once('.').map_or("", |(_, kind)| kind),
    }
}

/// The parts of a code, in order: put together, they are the code.
pub fn parts<'a>(language: &str, code: &'a str) -> Vec<(Kind, &'a str)> {
    let mut all = Parts {
        code,
        from: 0,
        all: Vec::new(),
    };
    match how(&language.to_ascii_lowercase()) {
        How::Rules(rules) => with_rules(&mut all, rules),
        How::Tags => tags(&mut all),
        How::Difference => lines(&mut all, |line| match line.as_bytes().first() {
            _ if line.starts_with("+++") || line.starts_with("---") => Kind::Name,
            Some(b'+') => Kind::Added,
            Some(b'-') => Kind::Removed,
            Some(b'@') => Kind::Place,
            _ => Kind::Plain,
        }),
        How::Markdown => lines(&mut all, |line| match line.trim_start() {
            it if it.starts_with('#') => Kind::Keyword,
            it if it.starts_with("```") || it.starts_with('>') => Kind::Remark,
            it if it.starts_with("- ") || it.starts_with("* ") => Kind::Plain,
            _ => Kind::Plain,
        }),
        How::Unknown => {}
    }
    all.ends()
}

struct Parts<'a> {
    code: &'a str,
    /// What is before it was given.
    from: usize,
    all: Vec<(Kind, &'a str)>,
}

impl<'a> Parts<'a> {
    fn gives(&mut self, kind: Kind, from: usize, to: usize) {
        if kind == Kind::Plain || from >= to {
            return;
        }
        self.plain(from);
        self.all.push((kind, &self.code[from..to]));
        self.from = to;
    }

    fn plain(&mut self, to: usize) {
        if self.from < to {
            self.all.push((Kind::Plain, &self.code[self.from..to]));
            self.from = to;
        }
    }

    fn ends(mut self) -> Vec<(Kind, &'a str)> {
        self.plain(self.code.len());
        self.all
    }
}

fn lines(all: &mut Parts, kind: impl Fn(&str) -> Kind) {
    let mut at = 0;
    for line in all.code.split_inclusive('\n') {
        all.gives(kind(line), at, at + line.trim_end_matches('\n').len());
        at += line.len();
    }
}

/// Where what begins at `from` ends. `over`: it goes over the lines. One that nothing closes ends with its line.
fn quoted(code: &str, from: usize, mark: &str, over: bool) -> usize {
    let mut at = from + mark.len();
    let bytes = code.as_bytes();
    while at < bytes.len() {
        match bytes[at] {
            b'\\' => at += 2,
            b'\n' if !over => return at,
            _ if code[at..].starts_with(mark) => return at + mark.len(),
            _ => at += code[at..].chars().next().map_or(1, char::len_utf8),
        }
    }
    code.len()
}

fn is_of_a_word(it: char) -> bool {
    it.is_alphanumeric() || it == '_'
}

fn with_rules(all: &mut Parts, rules: &Rules) {
    let code = all.code;
    let mut at = 0;
    let mut before = '\n';
    while let Some(it) = code[at..].chars().next() {
        let rest = &code[at..];
        let next = at + it.len_utf8();
        let mut to = next;
        let mut kind = Kind::Plain;
        // `#` in the middle of a word, and `//` of an address, are no remark.
        let begins = |mark: &str| {
            let alone = mark != "#" || before.is_whitespace();
            rest.starts_with(mark) && alone && !(mark == "//" && before == ':')
        };
        if rules.remarks.iter().any(|it| begins(it)) {
            (kind, to) = (Kind::Remark, at + rest.find('\n').unwrap_or(rest.len()));
        } else if let Some((_, end)) = rules.around.iter().find(|it| rest.starts_with(it.0)) {
            let end = rest[2..]
                .find(end)
                .map_or(rest.len(), |it| it + 2 + end.len());
            (kind, to) = (Kind::Remark, at + end);
        } else if let Some(mark) = rules.long_quotes.iter().find(|it| rest.starts_with(**it)) {
            (kind, to) = (Kind::Text, quoted(code, at, mark, true));
        } else if rules.quotes.contains(&it) {
            (kind, to) = (Kind::Text, quoted(code, at, &rest[..it.len_utf8()], false));
        } else if it.is_ascii_digit() {
            let end = rest
                .find(|it: char| !is_of_a_word(it) && it != '.')
                .unwrap_or(rest.len());
            // `0..10` is two numbers.
            let end = rest[..end].find("..").unwrap_or(end);
            (kind, to) = (Kind::Number, at + end);
        } else if is_of_a_word(it) {
            let dashes = rules.keys;
            let end = rest.find(|it: char| !is_of_a_word(it) && !(dashes && it == '-'));
            let word = &rest[..end.unwrap_or(rest.len())];
            to = at + word.len();
            kind = word_is(rules, word, &code[to..]);
        }
        // A text before `:` is the name of what follows.
        if kind == Kind::Text && rules.keys && code[to..].trim_start_matches(' ').starts_with(':') {
            kind = Kind::Name;
        }
        all.gives(kind, at, to);
        before = code[at..to].chars().next_back().unwrap_or(it);
        at = to;
    }
}

fn word_is(rules: &Rules, word: &str, after: &str) -> Kind {
    let known = |all: &[&str]| match rules.any_case {
        true => all.iter().any(|it| it.eq_ignore_ascii_case(word)),
        false => all.contains(&word),
    };
    let next = after.trim_start_matches(' ');
    if rules.keys && (next.starts_with(':') || next.starts_with('=') || next.starts_with('{')) {
        return Kind::Name;
    }
    if known(rules.words) {
        return Kind::Keyword;
    }
    let is_called = after.starts_with('(') || after.starts_with("!(") || after.starts_with("::<");
    let capital = word.starts_with(|it: char| it.is_uppercase()) && word.len() > 1;
    if known(rules.types) || (rules.capital_is_type && capital) {
        return Kind::Type;
    }
    if is_called {
        Kind::Function
    } else {
        Kind::Plain
    }
}

/// `<name attribute="…">`, and what is between.
fn tags(all: &mut Parts) {
    let code = all.code;
    let mut at = 0;
    while let Some(open) = code[at..].find('<').map(|it| it + at) {
        if code[open..].starts_with("<!--") {
            let end = code[open..]
                .find("-->")
                .map_or(code.len(), |it| open + it + 3);
            all.gives(Kind::Remark, open, end);
            at = end;
            continue;
        }
        let begins = open + 1 + usize::from(code[open + 1..].starts_with('/'));
        let named = |from: usize| {
            let end =
                code[from..].find(|it: char| !is_of_a_word(it) && !matches!(it, '-' | ':' | '.'));
            end.map_or(code.len(), |it| from + it)
        };
        let end = named(begins);
        all.gives(Kind::Keyword, begins, end);
        at = end;
        while let Some(it) = code[at..].chars().next() {
            match it {
                '>' => break,
                '"' | '\'' => {
                    let to = quoted(code, at, &code[at..at + 1], true);
                    all.gives(Kind::Text, at, to);
                    at = to;
                }
                it if is_of_a_word(it) => {
                    let to = named(at);
                    all.gives(Kind::Name, at, to);
                    at = to;
                }
                it => at += it.len_utf8(),
            }
        }
    }
}

fn escaped(into: &mut String, text: &str) {
    for it in text.chars() {
        match it {
            '&' => into.push_str("&amp;"),
            '<' => into.push_str("&lt;"),
            '>' => into.push_str("&gt;"),
            '"' => into.push_str("&quot;"),
            it => into.push(it),
        }
    }
}

/// Past this, colours are waited for: what is longer is written as it is.
const LONGEST: usize = 60_000;

/// The code in HTML. All of it is escaped: nothing that somebody wrote is a tag.
pub fn html(language: &str, code: &str) -> String {
    let mut all = String::with_capacity(code.len() * 2);
    if code.len() > LONGEST {
        escaped(&mut all, code);
        return all;
    }
    for (kind, text) in parts(language, code) {
        match kind {
            Kind::Plain => escaped(&mut all, text),
            kind => {
                let _ = write!(all, "<i class=\"{}\">", kind.class());
                escaped(&mut all, text);
                all.push_str("</i>");
            }
        }
    }
    all
}

/// The same, a line at a time: a text that goes over two of them is coloured in both.
pub fn html_lines(language: &str, code: &str) -> Vec<String> {
    let mut all = vec![String::new()];
    let known = if code.len() > LONGEST { "" } else { language };
    for (kind, text) in parts(known, code) {
        for (n, text) in text.split('\n').enumerate() {
            if n > 0 {
                all.push(String::new());
            }
            let Some(line) = all.last_mut().filter(|_| !text.is_empty()) else {
                continue;
            };
            match kind {
                Kind::Plain => escaped(line, text),
                kind => {
                    let _ = write!(line, "<i class=\"{}\">", kind.class());
                    escaped(line, text);
                    line.push_str("</i>");
                }
            }
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(language: &str, code: &str) -> Vec<(Kind, String)> {
        let all = parts(language, code);
        let whole: String = all.iter().map(|it| it.1).collect();
        assert_eq!(whole, code, "{language}: something was lost");
        let kept = all.into_iter().filter(|it| it.0 != Kind::Plain);
        kept.map(|(kind, text)| (kind, text.to_string())).collect()
    }

    fn of(kind: Kind, all: &[(Kind, String)]) -> Vec<&str> {
        let all = all.iter().filter(|it| it.0 == kind);
        all.map(|it| it.1.as_str()).collect()
    }

    #[test]
    fn each_word_is_what_it_is() {
        let code = "/// Une « base ».\npub fn ouvrir(chemin: &Path) -> Result<Base> {\n    let n = 0..10; // rien\n    dire!(\"a \\\" b // c\")\n}";
        let all = said("rust", code);
        assert_eq!(of(Kind::Keyword, &all), ["pub", "fn", "let"]);
        assert_eq!(of(Kind::Type, &all), ["Path", "Result", "Base"]);
        assert_eq!(of(Kind::Function, &all), ["ouvrir", "dire"]);
        assert_eq!(of(Kind::Remark, &all), ["/// Une « base ».", "// rien"]);
        assert_eq!(of(Kind::Text, &all), ["\"a \\\" b // c\""]);
        assert_eq!(of(Kind::Number, &all), ["0", "10"]);
    }

    #[test]
    fn a_lifetime_is_not_the_beginning_of_a_text() {
        let all = said("rs", "fn un<'a>(it: &'a str) -> &'a str { it }");
        assert!(of(Kind::Text, &all).is_empty(), "{all:?}");
    }

    #[test]
    fn a_key_is_not_a_value() {
        let all = said("json", "{\"nom\": \"a:b\", \"n\": -1.5e3, \"ok\": true}");
        assert_eq!(of(Kind::Name, &all), ["\"nom\"", "\"n\"", "\"ok\""]);
        assert_eq!(of(Kind::Text, &all), ["\"a:b\""]);
        assert_eq!(of(Kind::Keyword, &all), ["true"]);
        let all = said(
            "toml",
            "[deps]\nserde-json = \"1\" # x\nurl = \"http://a#b\"",
        );
        assert_eq!(of(Kind::Name, &all), ["serde-json", "url"]);
        assert_eq!(of(Kind::Remark, &all), ["# x"]);
    }

    #[test]
    fn an_address_is_not_a_remark_and_sql_shouts() {
        let all = said("ts", "const a = b; // voir http://x\nfetch(c) /* d\ne */");
        assert_eq!(of(Kind::Remark, &all), ["// voir http://x", "/* d\ne */"]);
        let all = said("sql", "SELECT a FROM b WHERE c = 'd' -- e");
        assert_eq!(of(Kind::Keyword, &all), ["SELECT", "FROM", "WHERE"]);
        assert_eq!(of(Kind::Remark, &all), ["-- e"]);
        assert_eq!(of(Kind::Remark, &said("sh", "echo a#b # c")), ["# c"]);
    }

    #[test]
    fn nothing_that_was_written_is_a_tag() {
        let html = html("html", "<a href=\"x\">&amp;<script>1 < 2</script>");
        assert!(!html.contains("<a") && !html.contains("<script"), "{html}");
        assert!(html.contains("&amp;amp;"), "{html}");
    }

    #[test]
    fn a_text_that_goes_over_two_lines_is_coloured_in_both() {
        let lines = html_lines("rust", "/* a\nb */ x\n");
        assert_eq!(
            lines,
            [
                "<i class=\"po-c-remark\">/* a</i>",
                "<i class=\"po-c-remark\">b */</i> x",
                ""
            ]
        );
    }

    #[test]
    fn whatever_is_not_finished_is_given_back_whole() {
        for language in [
            "rust", "ts", "py", "json", "html", "diff", "md", "sh", "sql", "?",
        ] {
            for code in [
                "", "\"", "'é", "/*", "<", "</", "<a b='", "\\", "\"\\", "é\\", "1.", "#", "`a\nb",
                "\"\"\"x",
            ] {
                said(language, code);
            }
        }
        assert_eq!(language_of("src/a.test.ts"), "ts");
        assert_eq!(language_of("a/Dockerfile"), "dockerfile");
        assert_eq!(language_of("LICENSE"), "");
    }
}
