//! A tool server that is a program of this machine: it is asked on its input, one message a line, and answers on its
//! output. What it says besides, on its error output, is kept: it is there that it tells why it does not start.

use super::questions::Questions;
use super::{make_request, InitializeResult, JsonRpcRequest, McpClient, McpToolDef};
use anyhow::{anyhow, Context, Result};
use serde::Serialize;
use serde_json::Value;
use std::collections::HashMap;
use std::process::Stdio;
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinSet;
use tokio::time::timeout;
use tracing::debug;

/// How long a program that was told that it is over has to end by itself.
const TO_END: Duration = Duration::from_secs(2);
/// How long to wait, once its output is closed, for how it ended and for its last words.
const TO_SAY_WHY: Duration = Duration::from_millis(500);

/// A program, and the line to it.
#[derive(Debug)]
pub struct StdioMcpClient {
    /// Killed with the client.
    child: Arc<tokio::sync::Mutex<Child>>,
    /// What is written to the program goes through here, and is written whole: a question whose answer is not waited
    /// for any more must not leave half a line behind. Taken, the program is told that it is over.
    input: Mutex<Option<mpsc::UnboundedSender<Vec<u8>>>>,
    questions: Arc<Questions>,
    words: Arc<Words>,
    /// Those who write, and listen: they stop with the client.
    _at_work: JoinSet<()>,
}

/// Directories where user-installed tools (`npx`, `uvx`, `node`…) usually live.
/// A service started by launchd/systemd only gets a minimal `PATH`
/// (`/usr/bin:/bin:…`), so `npx` is not found and every stdio server fails to spawn.
const EXTRA_PATH_DIRS: &[&str] = &["/opt/homebrew/bin", "/opt/homebrew/sbin", "/usr/local/bin"];
const EXTRA_HOME_DIRS: &[&str] = &[
    ".local/bin",
    ".cargo/bin",
    ".volta/bin",
    ".bun/bin",
    ".deno/bin",
];

/// `base` PATH followed by the well-known tool directories that are missing from it.
/// The base order is kept first so an explicit configuration always wins.
pub(crate) fn augmented_path(base: Option<&str>, home: Option<&str>) -> String {
    let mut dirs: Vec<String> = base
        .unwrap_or("")
        .split(':')
        .filter(|d| !d.is_empty())
        .map(str::to_string)
        .collect();
    let extras = EXTRA_PATH_DIRS.iter().map(|d| d.to_string()).chain(
        home.into_iter()
            .flat_map(|h| EXTRA_HOME_DIRS.iter().map(move |d| format!("{h}/{d}"))),
    );
    for d in extras {
        if !dirs.contains(&d) {
            dirs.push(d);
        }
    }
    dirs.join(":")
}

impl StdioMcpClient {
    /// Starts the program.
    ///
    /// It gets the variables given for it, and those of this server that any program started for somebody may have (the
    /// rule of the agents): not the password of the base, nor the secret that signs the sessions.
    pub async fn spawn(
        command: &str,
        args: &[String],
        env: &HashMap<String, String>,
    ) -> Result<Self> {
        debug!(command, "Spawning MCP server (stdio)");

        // The child's PATH: the one configured for this server, else ours, widened with
        // the usual tool directories (see `augmented_path`).
        let base_path = env
            .get("PATH")
            .cloned()
            .or_else(|| std::env::var("PATH").ok());
        let path = augmented_path(base_path.as_deref(), std::env::var("HOME").ok().as_deref());

        let mut child = Command::new(command)
            .args(args)
            .env_clear()
            .envs(crate::chat::manager::child_env())
            .envs(env)
            .env("PATH", &path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("Failed to spawn MCP server: {}", command))?;

        let missing = |what| anyhow!("Failed to capture the {what} of the MCP server");
        let input = child.stdin.take().ok_or_else(|| missing("input"))?;
        let output = child.stdout.take().ok_or_else(|| missing("output"))?;
        let errors = child.stderr.take().ok_or_else(|| missing("error output"))?;

        let child = Arc::new(tokio::sync::Mutex::new(child));
        let questions = Arc::new(Questions::default());
        let words = Arc::new(Words::without(env));
        let (to_input, lines) = mpsc::unbounded_channel();
        let (all_said, said_all) = oneshot::channel();

        let mut at_work = JoinSet::new();
        at_work.spawn(write(input, lines));
        at_work.spawn({
            let words = words.clone();
            async move {
                words.listen(errors).await;
                let _ = all_said.send(());
            }
        });
        at_work.spawn({
            let (questions, words) = (questions.clone(), words.clone());
            let (child, to_input) = (Arc::downgrade(&child), to_input.downgrade());
            async move {
                hear(output, &questions, to_input).await;
                let ended = how_it_ended(child).await;
                let _ = timeout(TO_SAY_WHY, said_all).await;
                questions.close(match words.last() {
                    Some(said) => format!("{ended}: {said}"),
                    None => format!("{ended}, without saying why"),
                });
            }
        });

        Ok(Self {
            child,
            input: Mutex::new(Some(to_input)),
            questions,
            words,
            _at_work: at_work,
        })
    }

    fn input(&self) -> std::sync::MutexGuard<'_, Option<mpsc::UnboundedSender<Vec<u8>>>> {
        self.input.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn tell(&self, message: &impl Serialize) -> Result<()> {
        let line = line_of(message)?;
        // Without anyone to write it, the program is ending: who waits for an answer is told so.
        if let Some(input) = &*self.input() {
            let _ = input.send(line);
        }
        Ok(())
    }

    async fn ask(&self, request: JsonRpcRequest) -> Result<Value> {
        let question = self.questions.ask(request.id)?;
        self.tell(&request)?;
        question.answered().await
    }
}

fn line_of(message: &impl Serialize) -> Result<Vec<u8>> {
    let mut line = serde_json::to_vec(message)?;
    line.push(b'\n');
    Ok(line)
}

/// Writes the lines, one after the other. With the last who could send one, the input is closed.
async fn write(mut input: ChildStdin, mut lines: mpsc::UnboundedReceiver<Vec<u8>>) {
    while let Some(line) = lines.recv().await {
        if input.write_all(&line).await.is_err() || input.flush().await.is_err() {
            return;
        }
    }
}

/// Listens to what the program answers, until it closes its output.
async fn hear(
    output: ChildStdout,
    questions: &Questions,
    input: mpsc::WeakUnboundedSender<Vec<u8>>,
) {
    let mut output = BufReader::new(output);
    let mut line = Vec::new();
    while let Ok(1..) = output.read_until(b'\n', &mut line).await {
        let answer = questions.hear(String::from_utf8_lossy(&line).trim());
        line.clear();
        if let (Some(Ok(answer)), Some(input)) = (answer.as_ref().map(line_of), input.upgrade()) {
            let _ = input.send(answer);
        }
    }
}

async fn how_it_ended(child: Weak<tokio::sync::Mutex<Child>>) -> String {
    let ended = async { child.upgrade()?.lock().await.wait().await.ok() };
    match timeout(TO_SAY_WHY, ended).await {
        Ok(Some(status)) => format!("the program stopped ({status})"),
        _ => "the program closed its output".to_string(),
    }
}

/// The last things that a program said on its error output.
struct Words {
    said: Mutex<Vec<u8>>,
    /// What it was given: it may repeat it (« invalid token: … »), and its words are shown.
    given: Vec<String>,
}

impl std::fmt::Debug for Words {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Words")
    }
}

impl Words {
    /// What is kept of what was said, in bytes.
    const KEPT: usize = 8 * 1024;
    const LINES: usize = 12;
    /// A shorter value is a setting (`1`, `true`), not a secret.
    const A_SECRET: usize = 5;

    fn without(env: &HashMap<String, String>) -> Self {
        let mut given: Vec<_> = env
            .iter()
            .filter(|(name, value)| *name != "PATH" && value.len() >= Self::A_SECRET)
            .map(|(_, value)| value.clone())
            .collect();
        // One may hold another.
        given.sort_by_key(|value| std::cmp::Reverse(value.len()));
        Self {
            said: Mutex::default(),
            given,
        }
    }

    async fn listen(&self, mut errors: ChildStderr) {
        let mut piece = [0; 1024];
        while let Ok(read @ 1..) = errors.read(&mut piece).await {
            self.keep(&piece[..read]);
        }
    }

    fn keep(&self, piece: &[u8]) {
        let mut said = self.said.lock().unwrap_or_else(PoisonError::into_inner);
        said.extend_from_slice(piece);
        if said.len() > Self::KEPT {
            let too_much = said.len() - Self::KEPT;
            // Not from the middle of a word: it could be the end of a secret, that nothing would recognize.
            let cut = said[too_much..].iter().position(u8::is_ascii_whitespace);
            let cut = cut.map_or(said.len(), |word| too_much + word);
            said.drain(..cut);
        }
    }

    /// Its last lines, without its colours, the stack of its calls nor what it was given.
    fn last(&self) -> Option<String> {
        let said = {
            let said = self.said.lock().unwrap_or_else(PoisonError::into_inner);
            String::from_utf8_lossy(&said).into_owned()
        };
        let mut said = without_colours(&said);
        for given in &self.given {
            said = said.replace(given, "…");
        }
        let lines: Vec<_> = said
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with("at "))
            .collect();
        let last = &lines[lines.len().saturating_sub(Self::LINES)..];
        (!last.is_empty()).then(|| last.join("\n"))
    }
}

/// Without the escape sequences of a terminal (`ESC [ … letter`).
fn without_colours(said: &str) -> String {
    let mut kept = String::with_capacity(said.len());
    let mut letters = said.chars();
    while let Some(letter) = letters.next() {
        if letter != '\u{1b}' {
            kept.push(letter);
        } else if letters.next() == Some('[') {
            letters.by_ref().find(|end| ('@'..='~').contains(end));
        }
    }
    kept
}

#[async_trait::async_trait]
impl McpClient for StdioMcpClient {
    async fn initialize(&self) -> Result<InitializeResult> {
        let params = crate::mcp_federation::initialize_params();
        let itself = self.ask(make_request("initialize", Some(params))).await?;
        Ok(serde_json::from_value(itself)?)
    }

    async fn initialized_notification(&self) -> Result<()> {
        self.tell(&super::initialized())
    }

    async fn tools_list(&self) -> Result<Vec<McpToolDef>> {
        super::every_tool(|request| self.ask(request)).await
    }

    async fn call_tool(&self, name: &str, arguments: Option<Value>) -> Result<Value> {
        self.ask(super::call_of(name, arguments)).await
    }

    async fn ping(&self) -> Result<()> {
        self.ask(make_request("ping", None)).await.map(drop)
    }

    /// Closes the input, which tells the program that it is over, then stops it when it stays.
    async fn shutdown(&self) -> Result<()> {
        self.input().take();
        let mut child = self.child.lock().await;
        if timeout(TO_END, child.wait()).await.is_err() {
            let _ = child.kill().await;
        }
        Ok(())
    }

    fn transport_name(&self) -> &'static str {
        "stdio"
    }

    fn last_words(&self) -> Option<String> {
        self.words.last()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    /// A program written in `sh`, which has `read` and `printf`.
    async fn program(script: &str, env: &[(&str, &str)]) -> StdioMcpClient {
        let env = env.iter();
        let env = env.map(|(name, value)| (name.to_string(), value.to_string()));
        StdioMcpClient::spawn("sh", &["-c".into(), script.into()], &env.collect())
            .await
            .unwrap()
    }

    /// Answers what it is asked, with the number of the question.
    const ANSWERS: &str = r#"
        answer() { printf '{"jsonrpc":"2.0","id":%s,"result":{"asked":%s}}\n' "$1" "$1"; }
        number() { printf '%s' "$1" | sed 's/.*"id":\([0-9]*\).*/\1/'; }
    "#;

    #[test]
    fn test_augmented_path_adds_homebrew_to_minimal_launchd_path() {
        let p = augmented_path(Some("/usr/bin:/bin:/usr/sbin:/sbin"), Some("/Users/x"));
        let dirs: Vec<&str> = p.split(':').collect();
        assert_eq!(&dirs[..4], ["/usr/bin", "/bin", "/usr/sbin", "/sbin"]);
        assert!(dirs.contains(&"/opt/homebrew/bin"));
        assert!(dirs.contains(&"/Users/x/.local/bin"));
    }

    #[test]
    fn test_augmented_path_keeps_configured_order_and_does_not_duplicate() {
        let p = augmented_path(Some("/opt/homebrew/bin:/custom"), None);
        let dirs: Vec<&str> = p.split(':').collect();
        assert_eq!(dirs[0], "/opt/homebrew/bin");
        assert_eq!(
            dirs.iter().filter(|d| **d == "/opt/homebrew/bin").count(),
            1
        );
        assert!(!dirs.iter().any(|d| d.contains(".local")));
    }

    #[test]
    fn test_augmented_path_without_base() {
        let p = augmented_path(None, None);
        assert!(p.starts_with("/opt/homebrew/bin"));
        assert!(!p.starts_with(':'));
    }

    /// `sh` lives in /bin; the child PATH is widened, never narrowed.
    #[tokio::test]
    async fn a_program_that_stops_says_why() {
        let stops = "printf '\\033[31mError: %s is refused\\033[0m\\n    at main (x.js:1)\\n' \"$TOKEN\" >&2; exit 3";
        let stopped = program(stops, &[("TOKEN", "a-secret-word")]).await;
        let why = stopped.initialize().await.unwrap_err().to_string();
        assert_eq!(
            why,
            "the program stopped (exit status: 3): Error: … is refused"
        );
        // And not a broken pipe, the next time.
        assert_eq!(stopped.ping().await.unwrap_err().to_string(), why);
    }

    #[tokio::test]
    async fn a_call_given_up_does_not_give_its_answer_to_the_next() {
        let slow = format!("{ANSWERS} read one; read two; answer $(number \"$one\"); echo loading; answer $(number \"$two\"); cat >/dev/null");
        let slow = program(&slow, &[]).await;
        let given_up = timeout(Duration::from_millis(50), slow.call_tool("a", None)).await;
        assert!(given_up.is_err());
        let next = make_request("ping", None);
        let number = next.id;
        assert_eq!(slow.ask(next).await.unwrap()["asked"], number);
    }

    #[tokio::test]
    async fn two_calls_at_once_each_get_their_answer() {
        let back = format!("{ANSWERS} read one; read two; answer $(number \"$two\"); answer $(number \"$one\"); cat >/dev/null");
        let back = program(&back, &[]).await;
        let (first, second) = (make_request("a", None), make_request("b", None));
        let numbers = (first.id, second.id);
        let (first, second) = tokio::join!(back.ask(first), back.ask(second));
        assert_eq!(first.unwrap()["asked"], numbers.0);
        assert_eq!(second.unwrap()["asked"], numbers.1);
    }

    #[tokio::test]
    async fn a_program_has_what_it_is_given_and_not_the_secrets_of_the_server() {
        let tells = program("env | cut -d= -f1 >&2", &[("GIVEN", "one")]).await;
        let why = tells.ping().await.unwrap_err().to_string();
        let (_, names) = why.split_once("): ").unwrap();
        assert!(names.lines().any(|name| name == "GIVEN"), "{names}");
        let may_have: Vec<_> = crate::chat::manager::child_env().collect();
        // Those that a shell adds of its own.
        let of_the_shell = ["GIVEN", "PATH", "PWD", "OLDPWD", "SHLVL", "_"];
        for name in names.lines().filter(|name| !of_the_shell.contains(name)) {
            assert!(may_have.iter().any(|(kept, _)| kept == name), "{name}");
        }
    }

    #[tokio::test]
    async fn a_program_is_told_that_it_is_over_before_it_is_stopped() {
        let ends = program("cat >/dev/null; echo tidied >&2", &[]).await;
        let started = std::time::Instant::now();
        ends.shutdown().await.unwrap();
        assert!(started.elapsed() < TO_END);
        let why = ends.ping().await.unwrap_err().to_string();
        assert!(why.ends_with("tidied"), "{why}");
    }

    #[test]
    fn what_is_kept_of_a_long_talk_starts_at_a_word() {
        let words = Words::without(&HashMap::from([("KEY".into(), "0123456789".into())]));
        for _ in 0..2_000 {
            words.keep(b"key 0123456789\n");
        }
        assert!(words.said.lock().unwrap().len() <= Words::KEPT);
        let last = words.last().unwrap();
        assert!(
            !last.contains(|letter: char| letter.is_ascii_digit()),
            "{last}"
        );
        assert_eq!(last.lines().count(), Words::LINES);
    }
}
