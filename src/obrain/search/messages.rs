//! What is said in the conversations. The chat stores the messages of each turn, reads those of a
//! conversation older than its events, and searches them all.
//!
//! Differences with the index that the SDK keeps in Meilisearch:
//!
//! - a message is found by what it says and by its summary, no longer by the role of its author (`assistant`
//!   found every answer);
//! - two messages of the same second are in the order of their turn, the question before the answer.
//!
//! The SDK also describes whole conversations: PO neither writes nor reads that, and it is refused here.

use nexus_claude::memory::{
    ConversationDocument, GetMessagesOptions, InMemoryMemoryProvider, MemoryConfig, MemoryError,
    MemoryResult, MessageSearchHit, MessageSearchOptions, MessageSort, PaginatedMessages,
    QueryContext, ScoredMemoryResult,
};

use super::*;

/// When, in which turn, and whether it is an answer.
pub(super) type Rang = (i64, usize, bool);

impl Document for MessageDocument {
    const GENRE: Genre = Genre::Message;
    fn id(&self) -> &str {
        &self.id
    }
    fn texte(&self) -> String {
        let resume = self.summary.as_deref();
        joindre(&[&self.content, resume.unwrap_or_default()], &[])
    }
    fn cles(&self) -> Cles {
        Cles {
            a: Some(self.conversation_id.clone()),
            b: self.cwd.clone(),
            rang: Some((self.created_at, self.turn_index, self.role != "user")),
            ..Cles::default()
        }
    }
}

/// The SDK knows no error but its own.
fn erreur(e: anyhow::Error) -> MemoryError {
    MemoryError::Config(format!("{e:#}"))
}

impl ObrainSearchStore {
    async fn chercher_messages(
        &self,
        requete: &str,
        limite: usize,
        filtre: impl Fn(&Cles) -> bool + Send + 'static,
    ) -> MemoryResult<Vec<SearchHit<MessageDocument>>> {
        const METHODE: &str = "MemoryProvider::search_messages";
        let trouves = self.chercher(METHODE, requete, limite, Box::new(filtre));
        trouves.await.map_err(erreur)
    }
}

#[async_trait]
impl MemoryProvider for ObrainSearchStore {
    async fn store_message(&self, message: &MessageDocument) -> MemoryResult<()> {
        self.store_messages(std::slice::from_ref(message)).await
    }

    async fn store_messages(&self, messages: &[MessageDocument]) -> MemoryResult<()> {
        self.indexer(messages).await.map_err(erreur)
    }

    async fn get_conversation_messages(
        &self,
        conversation_id: &str,
        options: Option<GetMessagesOptions>,
    ) -> MemoryResult<PaginatedMessages> {
        let options = options.unwrap_or_default();
        let (limit, offset) = (options.effective_limit(), options.effective_offset());
        let lu = self.lu(Genre::Message).await.map_err(erreur)?;
        let lire = |db: &ObrainDB, _: &Etat| {
            let corpus = lu.corpus()?;
            let places = corpus.conversations.get(conversation_id);
            let mut places: Vec<_> = places.into_iter().flatten().collect();
            if options.effective_sort() == MessageSort::TurnIndex {
                places.sort_by_key(|((_, tour, reponse), _)| (*tour, *reponse));
            }
            if options.is_newest_first() {
                places.reverse();
            }
            let page = places.iter().skip(offset).take(limit);
            let page = page.filter_map(|(_, id)| corpus.docs.get(id));
            let page = page.filter_map(|e| document_lu(db, e.noeud).transpose());
            Ok((page.collect::<Result<Vec<_>>>()?, places.len()))
        };
        let (messages, total_count) = self.graphe().lire(lire).map_err(erreur)?;
        Ok(PaginatedMessages {
            has_more: offset + messages.len() < total_count,
            messages,
            total_count,
            offset,
            limit,
        })
    }

    async fn count_conversation_messages(&self, conversation_id: &str) -> MemoryResult<usize> {
        let lu = self.lu(Genre::Message).await.map_err(erreur)?;
        let compter = |_: &ObrainDB, _: &Etat| {
            let corpus = lu.corpus()?;
            let places = corpus.conversations.get(conversation_id);
            Ok(places.map_or(0, BTreeSet::len))
        };
        self.graphe().lire(compter).map_err(erreur)
    }

    async fn search_messages(
        &self,
        query: &str,
        options: &MessageSearchOptions,
    ) -> MemoryResult<Vec<MessageSearchHit>> {
        let voulue = options.conversation_id.clone();
        let filtre = move |c: &Cles| voulue.is_none() || c.a == voulue;
        let limite = options.offset.saturating_add(options.limit);
        let trouves = self.chercher_messages(query, limite, filtre).await?;
        let trouves = trouves.into_iter().skip(options.offset);
        let trouves = trouves.map(|t| MessageSearchHit {
            document: t.document,
            ranking_score: t.score,
        });
        Ok(trouves.collect())
    }

    /// The SDK ranks what this index finds.
    async fn retrieve_context(
        &self,
        context: &QueryContext,
        limit: usize,
    ) -> MemoryResult<Vec<ScoredMemoryResult>> {
        let ici = context.cwd.clone();
        let filtre = move |c: &Cles| ici.is_none() || c.b == ici;
        let trouves = self.chercher_messages(&context.query, limit * 2, filtre);
        let trouves: Vec<_> = trouves.await?.into_iter().map(|t| t.document).collect();
        let sdk = InMemoryMemoryProvider::new(MemoryConfig::default());
        sdk.store_messages(&trouves).await?;
        sdk.retrieve_context(context, limit).await
    }

    async fn update_conversation(&self, _: &ConversationDocument) -> MemoryResult<()> {
        refus("MemoryProvider::update_conversation", CONVERSATIONS).map_err(erreur)
    }

    async fn list_conversations(
        &self,
        _limit: usize,
        _offset: usize,
    ) -> MemoryResult<Vec<ConversationDocument>> {
        refus("MemoryProvider::list_conversations", CONVERSATIONS).map_err(erreur)
    }

    async fn health_check(&self) -> MemoryResult<bool> {
        self.graphe().garde().map_err(erreur)?;
        Ok(true)
    }
}

const CONVERSATIONS: &str = "PO ne garde pas de description des conversations";
