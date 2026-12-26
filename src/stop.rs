//! The end of `orchestrator serve`, when it is asked to stop: Ctrl-C, or the SIGTERM of who supervises it.
//!
//! What is under way ends and the base is closed ([`crate::start_engine`]). Then the process ends by the signal that asked: a
//! supervisor sees what it always saw (`docs/guides/supervision.md`). Asked twice, it ends at once. What agents were doing is
//! cut, as by a crash: the next start takes it up again (`chat/manager/recovery.rs`).

/// The signal that asked.
#[cfg(unix)]
static ASKED: std::sync::OnceLock<i32> = std::sync::OnceLock::new();

/// Resolves when this process is asked to stop. Until somebody waits for it, a signal ends the process as it always did: a
/// server that starts has nothing to end.
#[cfg(unix)]
pub async fn asked() {
    use tokio::signal::unix::{signal, SignalKind};
    let (Ok(mut term), Ok(mut int)) = (
        signal(SignalKind::terminate()),
        signal(SignalKind::interrupt()),
    ) else {
        tracing::warn!("The signals cannot be heard: a stop cuts this server short");
        return std::future::pending().await;
    };
    let by = tokio::select! {
        _ = term.recv() => libc::SIGTERM,
        _ = int.recv() => libc::SIGINT,
    };
    tracing::info!(signal = by, "Asked to stop");
    let _ = ASKED.set(by);
    for signal in [libc::SIGTERM, libc::SIGINT] {
        // SAFETY: the default action of a signal runs none of our code.
        unsafe { libc::signal(signal, libc::SIG_DFL) };
    }
}

#[cfg(not(unix))]
pub async fn asked() {
    if tokio::signal::ctrl_c().await.is_err() {
        std::future::pending().await
    }
}

/// Ends the process as it was asked to.
pub fn end() -> ! {
    #[cfg(unix)]
    if let Some(&by) = ASKED.get() {
        // SAFETY: its default action is back (`asked`), and ends the process.
        unsafe { libc::raise(by) };
        // The first process of a container is not ended by it.
        std::process::exit(128 + by);
    }
    std::process::exit(0)
}

#[cfg(all(test, unix))]
mod tests {
    use std::io::{BufRead, BufReader};
    use std::os::unix::process::ExitStatusExt;
    use std::process::{Command, Stdio};

    const ITSELF: &str = "stop::tests::a_process_that_is_asked_to_stop";

    #[tokio::test]
    #[ignore = "a process of the next one"]
    async fn a_process_that_is_asked_to_stop() {
        let mut asked = std::pin::pin!(super::asked());
        assert!(futures::poll!(&mut asked).is_pending());
        println!("\nit listens");
        asked.await;
        println!("\nit ends");
        super::end();
    }

    #[test]
    fn it_does_what_it_has_to_and_ends_by_the_signal_that_asked() {
        for signal in [libc::SIGTERM, libc::SIGINT] {
            let mut process = Command::new(std::env::current_exe().unwrap())
                .args([ITSELF, "--exact", "--ignored", "--nocapture"])
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let mut says = BufReader::new(process.stdout.take().unwrap()).lines();
            let mut hears = |wanted: &str| says.any(|line| line.unwrap() == wanted);
            assert!(hears("it listens"));
            // SAFETY: a signal to a process of this test, that was not waited for yet.
            assert_eq!(unsafe { libc::kill(process.id() as i32, signal) }, 0);
            assert!(hears("it ends"));
            assert_eq!(process.wait().unwrap().signal(), Some(signal));
        }
    }
}
