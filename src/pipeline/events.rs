use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use tokio::sync::{mpsc, watch};

use crate::core::types::{OcrPageResult, TranslatedPage};

#[derive(Clone, Debug)]
pub struct CancellationToken {
    flag: Arc<AtomicBool>,
    tx: Arc<watch::Sender<bool>>,
    rx: watch::Receiver<bool>,
}

impl Default for CancellationToken {
    fn default() -> Self {
        Self::new()
    }
}

impl CancellationToken {
    pub fn new() -> Self {
        let (tx, rx) = watch::channel(false);
        Self {
            flag: Arc::new(AtomicBool::new(false)),
            tx: Arc::new(tx),
            rx,
        }
    }

    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
        let _ = self.tx.send(true);
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    pub async fn cancelled(&self) {
        if self.is_cancelled() {
            return;
        }
        let mut rx = self.rx.clone();
        if *rx.borrow() {
            return;
        }
        let _ = rx.wait_for(|v| *v).await;
    }
}

#[derive(Debug, Clone)]
pub struct PipelinePage {
    pub page: TranslatedPage,
    pub ocr: OcrPageResult,
}

#[derive(Debug, Clone)]
pub struct HeadlessRunResult {
    pub canonical_url: String,
    pub provider: String,
    pub title: Option<String>,
    pub warnings: Vec<String>,
    pub pages: Vec<PipelinePage>,
}

#[derive(Debug, Clone)]
pub enum PipelineEvent {
    StageStarted(String),
    PageProgress {
        current: usize,
        total: usize,
        message: String,
    },
    PageReady(PipelinePage),
    Warning(String),
    Completed(HeadlessRunResult),
    Cancelled,
    Failed(String),
}

#[derive(Clone)]
pub struct PipelineEventSink {
    on_event: Arc<dyn Fn(PipelineEvent) + Send + Sync>,
    on_notify: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl PipelineEventSink {
    pub fn noop() -> Self {
        Self {
            on_event: Arc::new(|_| {}),
            on_notify: None,
        }
    }

    pub fn from_fn(f: impl Fn(PipelineEvent) + Send + Sync + 'static) -> Self {
        Self {
            on_event: Arc::new(f),
            on_notify: None,
        }
    }

    pub fn from_fn_with_notify(
        f: impl Fn(PipelineEvent) + Send + Sync + 'static,
        notify: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        Self {
            on_event: Arc::new(f),
            on_notify: Some(Arc::new(notify)),
        }
    }

    pub fn from_mpsc(
        tx: mpsc::UnboundedSender<PipelineEvent>,
        notify: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Self {
        Self {
            on_event: Arc::new(move |ev| {
                let _ = tx.send(ev);
            }),
            on_notify: notify,
        }
    }

    pub fn emit(&self, event: PipelineEvent) {
        (self.on_event)(event);
        if let Some(ref notify) = self.on_notify {
            notify();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[tokio::test]
    async fn cancellation_token_wakes_waiters_and_tracks_flag() {
        let token = CancellationToken::new();
        assert!(!token.is_cancelled());

        let cloned = token.clone();
        let waiter = tokio::spawn(async move {
            cloned.cancelled().await;
            true
        });

        tokio::task::yield_now().await;
        token.cancel();
        assert!(token.is_cancelled());
        assert!(waiter.await.unwrap());
        // Calling cancelled() after already cancelled returns immediately.
        token.cancelled().await;
    }

    #[test]
    fn event_sink_emits_and_invokes_repaint_hook() {
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let notify_count = Arc::new(AtomicUsize::new(0));

        let events_c = Arc::clone(&events);
        let notify_c = Arc::clone(&notify_count);
        let sink = PipelineEventSink::from_fn_with_notify(
            move |ev| {
                events_c.lock().unwrap().push(ev);
            },
            move || {
                notify_c.fetch_add(1, Ordering::SeqCst);
            },
        );

        sink.emit(PipelineEvent::StageStarted("init".to_string()));
        sink.emit(PipelineEvent::Cancelled);

        assert_eq!(events.lock().unwrap().len(), 2);
        assert_eq!(notify_count.load(Ordering::SeqCst), 2);
    }
}
