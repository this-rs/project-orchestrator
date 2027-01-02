//! T7 — la révision d'une croyance.
//!
//! # Le défaut que ce module existe pour tuer
//!
//! `NoteStore::verify_assertion` (`notes/lifecycle.rs`) traite quatre des sept contrôles
//! (`DependsOn`, `Calls`, `NoCalls`, `Implements`) en rendant `passed: true` avec le message
//! « requires graph access ». Une assertion de relation **ne pouvait donc jamais échouer** :
//! elle était vérifiée au sens du code, et infalsifiable au sens du monde. C'est exactement
//! la croyance ancienne et fausse que rien ne vient corriger.
//!
//! Le graphe porte pourtant tout ce qu'il faut : `CALLS` (1 000 627 arêtes mesurées),
//! `IMPLEMENTS_TRAIT`, `IMPLEMENTS_FOR`, `DEPENDS_ON`, `IMPORTS`. Ce module les interroge.
//!
//! # Trois verdicts, pas deux
//!
//! Un booléen mentirait : « je ne sais pas vérifier » n'est pas « c'est vrai ». Un contrôle
//! qui demande le texte source (une signature) n'est pas vérifiable depuis le graphe, et le
//! dire est la seule réponse honnête — `Unverifiable` n'autorise aucune sanction.
//!
//! # Le contrat de `target` et `parameters`
//!
//! `assertion_rule.target` garde le format existant (`function:<nom>`, `file:<chemin>`,
//! `struct:<nom>`). Les relations nomment leur second terme dans `parameters` :
//!
//! | contrôle | `target` | `parameters` |
//! |---|---|---|
//! | `Exists` / `NotExists` | l'entité visée | — |
//! | `Calls` / `NoCalls` | `function:<appelant>` | `{"to": "function:<appelé>"}` |
//! | `Implements` | `struct:<type>` | `{"trait": "<nom>"}` |
//! | `DependsOn` | `file:<chemin>` | `{"on": "file:<chemin>"}` |
//! | `SignatureContains` | — | **non vérifiable** depuis le graphe |
//!
//! Mesuré avant d'écrire : le graphe porte **zéro** assertions (`assertion_rule` absent sur
//! ~30 000 notes). Ce contrat n'a donc aucune donnée existante à migrer — il est neuf, et
//! documenté plutôt que deviné.

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::neo4j::traits::GraphStore;
use crate::notes::models::{
    AssertionCheckType, AssertionResult, AssertionRule, Note, NoteStatus, ViolationAction,
};

/// Ce que le monde répond à une croyance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Le graphe confirme l'assertion.
    Holds(String),
    /// Le graphe la contredit.
    Fails(String),
    /// On ne peut pas la trancher ici — et ce n'est pas une confirmation.
    Unverifiable(String),
}

/// Comment le graphe de code dit qu'une entité en touche une autre.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeLink {
    /// Une arête, de l'une à l'autre.
    Edge(&'static str),
    /// L'arête `IMPLEMENTS` d'une classe, ou un bloc `impl` qui est pour le type et qui réalise le trait.
    Implementation,
}

/// Le lien que nomme une assertion, entre ces deux genres d'entités ; `None` quand le graphe ne sait pas
/// le dire, ce qui n'est pas une réfutation. Un fichier dépend de ceux qu'il importe : aucune arête
/// `DEPENDS_ON` ne relie deux entités du code.
pub fn link_between(edge: &str, from: &str, to: &str) -> Option<CodeLink> {
    Some(match (edge, from, to) {
        ("CALLS", "function", "function") => CodeLink::Edge("CALLS"),
        ("IMPORTS" | "DEPENDS_ON", "file", "file") => CodeLink::Edge("IMPORTS"),
        ("IMPLEMENTS_TRAIT", "struct" | "enum", "trait") => CodeLink::Implementation,
        _ => return None,
    })
}

impl Verdict {
    /// L'assertion est-elle réfutée ? Seul `Fails` autorise une sanction.
    pub fn is_refuted(&self) -> bool {
        matches!(self, Verdict::Fails(_))
    }

    pub fn message(&self) -> &str {
        match self {
            Verdict::Holds(m) | Verdict::Fails(m) | Verdict::Unverifiable(m) => m,
        }
    }

    /// La forme persistée. `passed` reste faux pour un verdict invérifiable : on ne range
    /// pas « je ne sais pas » du côté du vrai. `details.unverifiable` le distingue.
    pub fn to_result(&self) -> AssertionResult {
        match self {
            Verdict::Holds(m) => AssertionResult::passed(m.clone()),
            Verdict::Fails(m) => AssertionResult::failed(m.clone()),
            Verdict::Unverifiable(m) => {
                // « Je ne sais pas » ne se range pas du côté du vrai : le verdict est faux
                // au sens de la vérification, et `details.unverifiable` dit pourquoi — pour
                // qu'aucune sanction ne s'applique à ce qu'on n'a pas su contrôler.
                let mut result = AssertionResult::failed(m.clone());
                result.details = Some(serde_json::json!({"unverifiable": true}));
                result
            }
        }
    }
}

/// Une croyance a-t-elle DÉRIVÉ ? La dérive est un passage de « tenue » à « réfutée » :
/// une assertion qui n'a jamais tenu n'est pas une dérive, c'est une erreur d'écriture.
pub fn has_drifted(previous: Option<&AssertionResult>, now: &Verdict) -> bool {
    match previous {
        Some(p) => p.passed && now.is_refuted(),
        None => false,
    }
}

/// Découpe `"function:foo"` en `("function", "foo")`.
fn split_target(target: &str) -> Option<(&str, &str)> {
    let (kind, name) = target.split_once(':')?;
    if name.is_empty() {
        return None;
    }
    Some((kind, name))
}

/// « Absent du graphe » n'est une réfutation que si le graphe a été synchronisé.
///
/// La présence est monotone sous indexation (on n'ajoute que des nœuds, on n'en retire
/// pas) : elle est toujours digne de confiance, même sur un graphe partiel. L'absence ne
/// l'est pas — sur un projet jamais synchronisé, « absent » veut dire « pas encore
/// indexé », pas « n'existe pas ». Une croyance fondée sur cette absence ne doit donc
/// jamais être RÉFUTÉE (et, sous `Block`, effacée) pour une question de calendrier de
/// synchro : elle devient invérifiable, et la raison le dit.
async fn absent(
    graph: &dyn GraphStore,
    project_id: Option<Uuid>,
    fails: String,
) -> anyhow::Result<Verdict> {
    if let Some(pid) = project_id {
        // `None` (projet introuvable) = on ne sait pas que le graphe est frais : l'absence
        // reste invérifiable. Seul `Some(true)` — la synchro a eu lieu — autorise à dire
        // « absent = n'existe pas ».
        match graph.project_synced(pid).await? {
            Some(true) => {}
            Some(false) | None => {
                return Ok(Verdict::Unverifiable(format!(
                    "le code du projet n'a jamais été synchronisé : « absent » n'est pas fiable ({fails})"
                )));
            }
        }
    }
    Ok(Verdict::Fails(fails))
}

/// Vérifie une assertion CONTRE LE GRAPHE.
pub async fn verify(graph: &dyn GraphStore, note: &Note) -> anyhow::Result<Verdict> {
    let Some(rule) = note.assertion_rule.as_ref() else {
        return Ok(Verdict::Unverifiable(
            "aucune procédure déclarée : rien à vérifier".into(),
        ));
    };
    // La portée de la croyance borne la vérification : `Function.name` est ambigu entre
    // projets, et se vérifier contre l'homonyme d'un autre projet rendrait un verdict faux
    // — puis, sous `Block`, effacerait une croyance juste.
    judge(graph, rule, note.project_id).await
}

async fn judge(
    graph: &dyn GraphStore,
    rule: &AssertionRule,
    project_id: Option<Uuid>,
) -> anyhow::Result<Verdict> {
    let params = rule.parameters.clone().unwrap_or(serde_json::Value::Null);
    let Some((kind, name)) = split_target(&rule.target) else {
        return Ok(Verdict::Unverifiable(format!(
            "cible illisible « {} » : attendu « <type>:<nom> »",
            rule.target
        )));
    };

    match rule.check_type {
        AssertionCheckType::SignatureContains => Ok(Verdict::Unverifiable(
            "une signature demande le texte source, pas le graphe".into(),
        )),

        AssertionCheckType::Exists => match graph.entity_exists(kind, name, project_id).await? {
            Some(true) => Ok(Verdict::Holds(format!("{kind} « {name} » existe"))),
            Some(false) => {
                absent(
                    graph,
                    project_id,
                    format!("{kind} « {name} » est absent du graphe"),
                )
                .await
            }
            None => Ok(Verdict::Unverifiable(format!(
                "type de cible « {kind} » inconnu du graphe"
            ))),
        },

        AssertionCheckType::NotExists => match graph.entity_exists(kind, name, project_id).await? {
            Some(true) => Ok(Verdict::Fails(format!(
                "{kind} « {name} » existe alors qu'il devrait être absent"
            ))),
            Some(false) => Ok(Verdict::Holds(format!("{kind} « {name} » est bien absent"))),
            None => Ok(Verdict::Unverifiable(format!(
                "type de cible « {kind} » inconnu du graphe"
            ))),
        },

        AssertionCheckType::Calls | AssertionCheckType::NoCalls => {
            let Some(to) = params.get("to").and_then(|v| v.as_str()) else {
                return Ok(Verdict::Unverifiable(
                    "Calls sans parameters.to : la cible de l'appel n'est pas nommée".into(),
                ));
            };
            let Some((to_kind, to_name)) = split_target(to) else {
                return Ok(Verdict::Unverifiable(format!(
                    "cible d'appel illisible « {to} »"
                )));
            };
            let Some(linked) = graph
                .entities_linked(kind, name, "CALLS", to_kind, to_name, project_id)
                .await?
            else {
                return Ok(Verdict::Unverifiable(format!(
                    "type de cible inconnu (« {kind} » ou « {to_kind} »)"
                )));
            };
            let wants = rule.check_type == AssertionCheckType::Calls;
            match (linked, wants) {
                (true, true) => Ok(Verdict::Holds(format!("{name} appelle bien {to_name}"))),
                (false, true) => {
                    absent(graph, project_id, format!("{name} n'appelle pas {to_name}")).await
                }
                (true, false) => Ok(Verdict::Fails(format!(
                    "{name} appelle {to_name} alors qu'il ne devrait pas"
                ))),
                (false, false) => Ok(Verdict::Holds(format!("{name} n'appelle pas {to_name}"))),
            }
        }

        AssertionCheckType::Implements => {
            let Some(trait_name) = params.get("trait").and_then(|v| v.as_str()) else {
                return Ok(Verdict::Unverifiable(
                    "Implements sans parameters.trait".into(),
                ));
            };
            let Some(linked) = graph
                .entities_linked(
                    kind,
                    name,
                    "IMPLEMENTS_TRAIT",
                    "trait",
                    trait_name,
                    project_id,
                )
                .await?
            else {
                return Ok(Verdict::Unverifiable("type de cible inconnu".into()));
            };
            Ok(if linked {
                Verdict::Holds(format!("{name} implémente {trait_name}"))
            } else {
                absent(
                    graph,
                    project_id,
                    format!("{name} n'implémente pas {trait_name}"),
                )
                .await?
            })
        }

        AssertionCheckType::DependsOn => {
            let Some(on) = params.get("on").and_then(|v| v.as_str()) else {
                return Ok(Verdict::Unverifiable("DependsOn sans parameters.on".into()));
            };
            let Some((on_kind, on_name)) = split_target(on) else {
                return Ok(Verdict::Unverifiable(format!("cible illisible « {on} »")));
            };
            let Some(linked) = graph
                .entities_linked(kind, name, "DEPENDS_ON", on_kind, on_name, project_id)
                .await?
            else {
                return Ok(Verdict::Unverifiable(format!(
                    "type de cible inconnu (« {kind} » ou « {on_kind} »)"
                )));
            };
            Ok(if linked {
                Verdict::Holds(format!("{name} dépend de {on_name}"))
            } else {
                absent(
                    graph,
                    project_id,
                    format!("{name} ne dépend pas de {on_name}"),
                )
                .await?
            })
        }
    }
}

/// Ce qu'une passe a fait. Publié, comme toute mesure de ce dépôt.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReverificationReport {
    pub checked: usize,
    pub held: usize,
    pub refuted: usize,
    pub unverifiable: usize,
    /// Passages de « tenue » à « réfutée » — la seule chose qui mérite le mot dérive.
    pub drifted: usize,
    pub flagged: usize,
    pub unsanctioned: usize,
    /// Croyances RÉVISÉES : passées en `obsolete` avec leur raison. La seule catégorie
    /// qui retire du savoir — elle doit donc être comptée à part et rester petite.
    pub revised: usize,
    /// Notes seulement SIGNALÉES qui tiennent de nouveau : le doute est levé.
    pub healed: usize,
    /// Croyances qu'on n'a pas pu vérifier du tout (le graphe a échoué sur celle-là).
    /// Comptées à part de `unverifiable` : « je ne sais pas trancher » n'est pas « je n'ai
    /// pas pu demander ». Sans ce compteur, une passe qui s'arrête au premier échec
    /// ressemble à une passe complète.
    pub errored: usize,
}

/// Re-vérifie les croyances, applique la sanction d'une réfutation, et persiste le verdict.
///
/// `Unverifiable` n'est jamais sanctionné : on ne casse pas une croyance parce qu'on ne sait
/// pas la contrôler.
///
/// Les trois sanctions ne sont pas symétriques, et c'est délibéré :
/// - `Warn` (défaut) trace sans toucher la note — `unsanctioned` ;
/// - `FlagNote` la passe en `needs_review` : un humain tranchera ;
/// - `Block` la RÉVISE (`obsolete`) — mais **seulement sur une dérive avérée**, c'est-à-dire
///   une croyance qui avait TENU puis ne tient plus. Une assertion qui n'a jamais tenu est
///   une règle mal écrite, pas une croyance démentie : la réviser effacerait une note dont
///   le seul tort est d'avoir été mal formulée.
///
/// La raison de la sanction est écrite SUR LE NŒUD (`revision_reason`), pas seulement dans
/// les journaux : sans elle, « pourquoi cette croyance est tombée » est indéchiffrable au
/// redémarrage suivant.
pub async fn reverify(
    graph: &dyn GraphStore,
    limit: usize,
) -> anyhow::Result<ReverificationReport> {
    let notes = graph.list_assertion_notes(limit).await?;
    let mut report = ReverificationReport::default();

    for note in notes {
        report.checked += 1;
        // Une lecture en échec ne doit pas rendre MUETTES toutes les croyances suivantes.
        // Avec un `?` ici, un hoquet du graphe sur la première laissait les 199 autres non
        // vérifiées, et le rapport avait la forme d'une passe complète. On compte, on nomme,
        // on continue — et `errored` rend le manque visible.
        let verdict = match verify(graph, &note).await {
            Ok(verdict) => verdict,
            Err(e) => {
                tracing::warn!(
                    note = %note.id,
                    error = %e,
                    "a belief could not be checked: the pass continues"
                );
                report.errored += 1;
                continue;
            }
        };
        let drifted = has_drifted(note.last_assertion_result.as_ref(), &verdict);

        let mut status: Option<NoteStatus> = None;
        let mut reason: Option<String> = None;
        match &verdict {
            Verdict::Holds(_) => {
                report.held += 1;
                // Une note seulement SIGNALÉE qui tient de nouveau n'est plus en doute :
                // on la remet active et la raison s'efface. Sans ça, un « à revoir »
                // resterait collé à une croyance que le monde vient de confirmer.
                // Une note RÉVISÉE (`obsolete`) n'est jamais ressuscitée par une passe :
                // la remplacer est une décision humaine (supersede), pas un effet de bord.
                if note.status == NoteStatus::NeedsReview {
                    status = Some(NoteStatus::Active);
                    report.healed += 1;
                }
            }
            // « Je ne sais pas » n'est pas « c'est faux » : aucune sanction, jamais.
            Verdict::Unverifiable(_) => report.unverifiable += 1,
            Verdict::Fails(message) => {
                report.refuted += 1;
                if drifted {
                    report.drifted += 1;
                }
                match note.assertion_rule.as_ref().map(|r| r.on_violation) {
                    Some(ViolationAction::Warn) | None => report.unsanctioned += 1,
                    Some(ViolationAction::FlagNote) => {
                        status = Some(NoteStatus::NeedsReview);
                        reason = Some(format!("à revoir : {message}"));
                        report.flagged += 1;
                    }
                    Some(ViolationAction::Block) if drifted => {
                        status = Some(NoteStatus::Obsolete);
                        reason = Some(format!("révisée sur dérive : {message}"));
                        report.revised += 1;
                    }
                    // `Block` sans dérive : la croyance n'a jamais tenu. On la signale, on
                    // ne l'efface pas — la révision est réservée à ce qui a été démenti.
                    Some(ViolationAction::Block) => {
                        status = Some(NoteStatus::NeedsReview);
                        reason = Some(format!(
                            "jamais tenue, jamais réfutée : {message} — règle à corriger"
                        ));
                        report.flagged += 1;
                    }
                }
            }
        }

        graph
            .record_assertion_check(note.id, &verdict.to_result(), status, reason.as_deref())
            .await?;
    }

    Ok(report)
}

/// Le budget du passage au démarrage : une re-vérification lente coûte la vérification,
/// jamais le démarrage.
pub const REVERIFY_BOOT_BUDGET: std::time::Duration = std::time::Duration::from_secs(30);

/// Combien de croyances on re-vérifie par passage. Au-delà, la suite attend le suivant.
pub const REVERIFY_LIMIT: usize = 200;

/// Re-vérifie les croyances une fois au démarrage, sous budget. `None` = pas de rapport
/// (budget épuisé ou erreur) — jamais une panique, jamais un démarrage refusé.
pub async fn reverify_at_boot(graph: &dyn GraphStore) -> Option<ReverificationReport> {
    match tokio::time::timeout(REVERIFY_BOOT_BUDGET, reverify(graph, REVERIFY_LIMIT)).await {
        Ok(Ok(report)) => {
            tracing::info!(
                checked = report.checked,
                held = report.held,
                refuted = report.refuted,
                unverifiable = report.unverifiable,
                errored = report.errored,
                drifted = report.drifted,
                flagged = report.flagged,
                "beliefs re-verified"
            );
            Some(report)
        }
        Ok(Err(e)) => {
            tracing::warn!(error = %e, "the beliefs could not be re-verified");
            None
        }
        Err(_) => {
            tracing::warn!("the belief re-verification timed out");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neo4j::mock::MockGraphStore;
    use crate::neo4j::traits::*;
    use crate::notes::models::{AssertionRule, NoteImportance, NoteType};

    fn a_belief(check: AssertionCheckType, target: &str, params: serde_json::Value) -> Note {
        let mut note = Note::new(
            None,
            NoteType::Assertion,
            "une croyance vérifiable".into(),
            "api".into(),
        );
        note.status = NoteStatus::Active;
        note.importance = NoteImportance::High;
        note.assertion_rule = Some(AssertionRule {
            check_type: check,
            target: target.into(),
            file_pattern: None,
            parameters: Some(params),
            on_violation: ViolationAction::FlagNote,
        });
        note
    }

    async fn seeded(note: &Note) -> MockGraphStore {
        let graph = MockGraphStore::new();
        graph.create_note(note).await.unwrap();
        graph
    }

    /// Crée un projet (éventuellement jamais synchronisé) pour tester la portée et le
    /// garde-fou de synchro : le mock répond « synced » selon `ProjectNode.last_synced`.
    async fn project(graph: &MockGraphStore, id: Uuid, synced: bool) {
        let mut p = crate::test_helpers::test_project_named(&format!("p-{id}"));
        p.id = id;
        p.last_synced = synced.then(chrono::Utc::now);
        graph.create_project(&p).await.unwrap();
    }

    /// LE test de T7 : une assertion de relation peut enfin ÊTRE FAUSSE. Avant ce module,
    /// `verify_assertion` rendait `passed: true` pour `Calls` avec le message « requires
    /// graph access » — une croyance infalsifiable.
    #[tokio::test]
    async fn a_missing_call_refutes_the_assertion() {
        let note = a_belief(
            AssertionCheckType::Calls,
            "function:main",
            serde_json::json!({"to": "function:gone"}),
        );
        let graph = seeded(&note).await;
        graph
            .belief_entities
            .write()
            .await
            .insert(("function".into(), "main".into()));

        let verdict = verify(&graph, &note).await.unwrap();
        assert!(verdict.is_refuted(), "{verdict:?}");
        assert!(verdict.message().contains("gone"), "{}", verdict.message());
    }

    #[tokio::test]
    async fn a_present_call_holds() {
        let note = a_belief(
            AssertionCheckType::Calls,
            "function:main",
            serde_json::json!({"to": "function:helper"}),
        );
        let graph = seeded(&note).await;
        graph.belief_links.write().await.insert((
            "function".into(),
            "main".into(),
            "CALLS".into(),
            "function".into(),
            "helper".into(),
        ));

        assert_eq!(
            verify(&graph, &note).await.unwrap(),
            Verdict::Holds("main appelle bien helper".into())
        );
    }

    #[tokio::test]
    async fn no_calls_is_refuted_by_a_call_that_exists() {
        let note = a_belief(
            AssertionCheckType::NoCalls,
            "function:main",
            serde_json::json!({"to": "function:forbidden"}),
        );
        let graph = seeded(&note).await;
        graph.belief_links.write().await.insert((
            "function".into(),
            "main".into(),
            "CALLS".into(),
            "function".into(),
            "forbidden".into(),
        ));

        assert!(verify(&graph, &note).await.unwrap().is_refuted());
    }

    #[tokio::test]
    async fn implements_is_checked_against_the_real_edge() {
        let note = a_belief(
            AssertionCheckType::Implements,
            "struct:Store",
            serde_json::json!({"trait": "Clone"}),
        );
        let graph = seeded(&note).await;
        let verdict = verify(&graph, &note).await.unwrap();
        assert!(verdict.is_refuted(), "{verdict:?}");
    }

    /// Un type de cible inconnu n'est PAS « absent » : c'est « je ne sais pas », et rien
    /// ne doit être sanctionné là-dessus.
    #[tokio::test]
    async fn an_unknown_target_kind_is_unverifiable_not_refuted() {
        let note = a_belief(
            AssertionCheckType::Exists,
            "banana:anything",
            serde_json::Value::Null,
        );
        let graph = seeded(&note).await;
        let verdict = verify(&graph, &note).await.unwrap();
        assert_eq!(
            verdict,
            Verdict::Unverifiable("type de cible « banana » inconnu du graphe".into())
        );
        assert!(!verdict.is_refuted());
    }

    /// Une signature demande le texte source : le dire est la seule réponse honnête.
    #[tokio::test]
    async fn a_signature_check_is_unverifiable() {
        let note = a_belief(
            AssertionCheckType::SignatureContains,
            "function:main",
            serde_json::Value::Null,
        );
        let graph = seeded(&note).await;
        let verdict = verify(&graph, &note).await.unwrap();
        assert!(matches!(verdict, Verdict::Unverifiable(_)), "{verdict:?}");
        assert!(!verdict.is_refuted());
    }

    #[tokio::test]
    async fn a_refutation_flags_the_note_and_records_the_verdict() {
        let note = a_belief(
            AssertionCheckType::Exists,
            "function:vanished",
            serde_json::Value::Null,
        );
        let graph = seeded(&note).await;

        let report = reverify(&graph, 10).await.unwrap();
        assert_eq!(report.checked, 1);
        assert_eq!(report.refuted, 1);
        assert_eq!(report.flagged, 1);
        assert_eq!(report.drifted, 0, "elle n'a jamais tenu : pas une dérive");

        let stored = graph.notes.read().await.get(&note.id).cloned().unwrap();
        assert_eq!(stored.status, NoteStatus::NeedsReview);
        let verdict = stored
            .last_assertion_result
            .expect("le verdict est persisté");
        assert!(!verdict.passed);
    }

    #[tokio::test]
    async fn an_unverifiable_verdict_sanctions_nothing() {
        let note = a_belief(
            AssertionCheckType::SignatureContains,
            "function:main",
            serde_json::Value::Null,
        );
        let graph = seeded(&note).await;

        let report = reverify(&graph, 10).await.unwrap();
        assert_eq!(report.unverifiable, 1);
        assert_eq!(
            report.flagged, 0,
            "on ne casse pas ce qu'on ne sait pas vérifier"
        );
        assert_eq!(
            graph.notes.read().await.get(&note.id).unwrap().status,
            NoteStatus::Active
        );
    }

    /// Le contrat avec le vérificateur AU SYNC : il ne prétend plus vérifier ce qu'il ne
    /// peut pas vérifier. Il rend « je ne sais pas », et le runner ne sanctionne pas dessus.
    #[test]
    fn the_file_level_verifier_no_longer_claims_relation_checks_pass() {
        use crate::notes::{FileInfo, NoteImportance, NoteType};

        let note = a_belief(
            AssertionCheckType::Calls,
            "function:main",
            serde_json::json!({"to": "function:helper"}),
        );
        let mut note = note;
        note.note_type = NoteType::Assertion;
        note.importance = NoteImportance::High;

        let file_info = FileInfo {
            path: "src/lib.rs".into(),
            functions: Vec::new(),
            structs: Vec::new(),
            symbols: Vec::new(),
            imports: Vec::new(),
        };
        let result = crate::notes::lifecycle::NoteLifecycleManager::new()
            .verify_assertion(&note, &file_info);

        assert!(
            !result.passed,
            "un contrôle de relation ne peut pas être « vrai » sans le graphe"
        );
        assert!(
            matches!(result.check_type, Some(AssertionCheckType::Calls)),
            "et le contrôle doit rester identifiable, pour que le runner sache qu'il ne \
             peut pas le trancher depuis un fichier"
        );
        assert!(
            result.message.contains("graphe"),
            "et le dire : {}",
            result.message
        );
    }

    /// La dérive est un PASSAGE : tenue hier, réfutée aujourd'hui.
    #[test]
    fn drift_is_a_passage_from_holding_to_refuted() {
        let held = AssertionResult::passed("ok");
        let refuted = Verdict::Fails("plus vrai".into());
        assert!(has_drifted(Some(&held), &refuted));
        assert!(
            !has_drifted(None, &refuted),
            "jamais tenu : erreur d'écriture"
        );
        assert!(!has_drifted(Some(&held), &Verdict::Holds("ok".into())));
        assert!(!has_drifted(
            Some(&AssertionResult::failed("déjà faux")),
            &refuted
        ));
    }

    #[tokio::test]
    async fn a_second_pass_sees_the_drift() {
        let note = a_belief(
            AssertionCheckType::Calls,
            "function:main",
            serde_json::json!({"to": "function:helper"}),
        );
        let graph = seeded(&note).await;
        graph.belief_links.write().await.insert((
            "function".into(),
            "main".into(),
            "CALLS".into(),
            "function".into(),
            "helper".into(),
        ));
        let first = reverify(&graph, 10).await.unwrap();
        assert_eq!(first.held, 1);

        // L'appel disparaît du graphe : la croyance dérive.
        graph.belief_links.write().await.clear();
        let second = reverify(&graph, 10).await.unwrap();
        assert_eq!(second.refuted, 1);
        assert_eq!(second.drifted, 1, "tenue puis réfutée : c'est une dérive");
    }

    // ---------------------------------------------------------------------------------
    // Chaque branche du jugement, une par une : « je ne sais pas » n'est jamais « faux ».
    // ---------------------------------------------------------------------------------

    fn is_unverifiable(v: &Verdict) -> bool {
        matches!(v, Verdict::Unverifiable(_))
    }

    async fn judge_alone(note: &Note) -> Verdict {
        verify(&seeded(note).await, note).await.unwrap()
    }

    #[tokio::test]
    async fn a_note_without_a_rule_is_unverifiable() {
        let mut note = a_belief(
            AssertionCheckType::Exists,
            "function:x",
            serde_json::Value::Null,
        );
        note.assertion_rule = None;
        let verdict = judge_alone(&note).await;
        assert!(is_unverifiable(&verdict), "{verdict:?}");
        assert!(verdict.message().contains("aucune procédure"));
    }

    #[tokio::test]
    async fn an_unreadable_target_is_unverifiable() {
        for target in ["function:", "sans-deux-points"] {
            let note = a_belief(AssertionCheckType::Exists, target, serde_json::Value::Null);
            let verdict = judge_alone(&note).await;
            assert!(is_unverifiable(&verdict), "{target} → {verdict:?}");
            assert!(
                verdict.message().contains("illisible"),
                "{}",
                verdict.message()
            );
        }
    }

    #[tokio::test]
    async fn exists_holds_when_the_entity_is_in_the_graph() {
        let note = a_belief(
            AssertionCheckType::Exists,
            "function:main",
            serde_json::Value::Null,
        );
        let graph = seeded(&note).await;
        graph
            .belief_entities
            .write()
            .await
            .insert(("function".into(), "main".into()));
        assert_eq!(
            verify(&graph, &note).await.unwrap(),
            Verdict::Holds("function « main » existe".into())
        );
    }

    #[tokio::test]
    async fn not_exists_is_judged_on_all_three_answers() {
        let present = a_belief(
            AssertionCheckType::NotExists,
            "struct:Old",
            serde_json::Value::Null,
        );
        let graph = seeded(&present).await;
        graph
            .belief_entities
            .write()
            .await
            .insert(("struct".into(), "Old".into()));
        assert!(verify(&graph, &present).await.unwrap().is_refuted());

        let absent = a_belief(
            AssertionCheckType::NotExists,
            "struct:Gone",
            serde_json::Value::Null,
        );
        assert_eq!(
            judge_alone(&absent).await,
            Verdict::Holds("struct « Gone » est bien absent".into())
        );

        let unknown = a_belief(
            AssertionCheckType::NotExists,
            "banana:x",
            serde_json::Value::Null,
        );
        assert!(is_unverifiable(&judge_alone(&unknown).await));
    }

    #[tokio::test]
    async fn a_call_check_needs_a_readable_callee_of_a_known_kind() {
        let no_to = a_belief(
            AssertionCheckType::Calls,
            "function:main",
            serde_json::json!({}),
        );
        let verdict = judge_alone(&no_to).await;
        assert!(is_unverifiable(&verdict));
        assert!(
            verdict.message().contains("parameters.to"),
            "{}",
            verdict.message()
        );

        let unreadable = a_belief(
            AssertionCheckType::Calls,
            "function:main",
            serde_json::json!({"to": "function:"}),
        );
        let verdict = judge_alone(&unreadable).await;
        assert!(is_unverifiable(&verdict));
        assert!(
            verdict.message().contains("illisible"),
            "{}",
            verdict.message()
        );

        let unknown = a_belief(
            AssertionCheckType::Calls,
            "banana:main",
            serde_json::json!({"to": "function:helper"}),
        );
        let verdict = judge_alone(&unknown).await;
        assert!(is_unverifiable(&verdict));
        assert!(!verdict.is_refuted(), "un type inconnu ne réfute rien");
    }

    #[tokio::test]
    async fn no_calls_holds_when_the_call_is_absent() {
        let note = a_belief(
            AssertionCheckType::NoCalls,
            "function:main",
            serde_json::json!({"to": "function:forbidden"}),
        );
        assert_eq!(
            judge_alone(&note).await,
            Verdict::Holds("main n'appelle pas forbidden".into())
        );
    }

    #[tokio::test]
    async fn implements_holds_on_the_edge_and_needs_a_trait_and_a_known_kind() {
        let note = a_belief(
            AssertionCheckType::Implements,
            "struct:Store",
            serde_json::json!({"trait": "Clone"}),
        );
        let graph = seeded(&note).await;
        graph.belief_links.write().await.insert((
            "struct".into(),
            "Store".into(),
            "IMPLEMENTS_TRAIT".into(),
            "trait".into(),
            "Clone".into(),
        ));
        assert_eq!(
            verify(&graph, &note).await.unwrap(),
            Verdict::Holds("Store implémente Clone".into())
        );

        let no_trait = a_belief(
            AssertionCheckType::Implements,
            "struct:Store",
            serde_json::json!({}),
        );
        let verdict = judge_alone(&no_trait).await;
        assert!(is_unverifiable(&verdict));
        assert!(verdict.message().contains("parameters.trait"));

        let unknown = a_belief(
            AssertionCheckType::Implements,
            "banana:Store",
            serde_json::json!({"trait": "Clone"}),
        );
        assert!(is_unverifiable(&judge_alone(&unknown).await));
    }

    #[tokio::test]
    async fn depends_on_is_judged_on_the_real_edge() {
        let note = a_belief(
            AssertionCheckType::DependsOn,
            "file:src/a.rs",
            serde_json::json!({"on": "file:src/b.rs"}),
        );
        let graph = seeded(&note).await;
        assert_eq!(
            verify(&graph, &note).await.unwrap(),
            Verdict::Fails("src/a.rs ne dépend pas de src/b.rs".into())
        );

        graph.belief_links.write().await.insert((
            "file".into(),
            "src/a.rs".into(),
            "DEPENDS_ON".into(),
            "file".into(),
            "src/b.rs".into(),
        ));
        assert_eq!(
            verify(&graph, &note).await.unwrap(),
            Verdict::Holds("src/a.rs dépend de src/b.rs".into())
        );
    }

    #[tokio::test]
    async fn depends_on_without_a_readable_known_target_is_unverifiable() {
        let cases = [
            ("file:src/a.rs", serde_json::json!({}), "parameters.on"),
            (
                "file:src/a.rs",
                serde_json::json!({"on": "file:"}),
                "illisible",
            ),
            (
                "file:src/a.rs",
                serde_json::json!({"on": "banana:x"}),
                "inconnu",
            ),
        ];
        for (target, params, said) in cases {
            let note = a_belief(AssertionCheckType::DependsOn, target, params.clone());
            let verdict = judge_alone(&note).await;
            assert!(is_unverifiable(&verdict), "{params} → {verdict:?}");
            assert!(
                verdict.message().contains(said),
                "{params} → {}",
                verdict.message()
            );
        }
    }

    /// `Warn` trace la réfutation sans toucher au statut de la note.
    #[tokio::test]
    async fn a_warn_refutation_is_counted_but_not_sanctioned() {
        let mut note = a_belief(
            AssertionCheckType::Exists,
            "function:vanished",
            serde_json::Value::Null,
        );
        if let Some(rule) = note.assertion_rule.as_mut() {
            rule.on_violation = ViolationAction::Warn;
        }
        let graph = seeded(&note).await;

        let report = reverify(&graph, 10).await.unwrap();
        assert_eq!(report.refuted, 1);
        assert_eq!(report.unsanctioned, 1);
        assert_eq!(report.flagged, 0);
        let stored = graph.notes.read().await.get(&note.id).cloned().unwrap();
        assert_eq!(
            stored.status,
            NoteStatus::Active,
            "Warn ne casse pas la note"
        );
        assert!(
            stored.last_assertion_result.is_some(),
            "mais le verdict est tracé"
        );
    }

    #[tokio::test]
    async fn the_boot_pass_returns_its_report() {
        let note = a_belief(
            AssertionCheckType::Exists,
            "function:vanished",
            serde_json::Value::Null,
        );
        let graph = seeded(&note).await;
        let report = reverify_at_boot(&graph)
            .await
            .expect("un rapport, sous budget");
        assert_eq!(report.checked, 1);
        assert_eq!(report.refuted, 1);
    }

    /// Les quatre contrôles de relation, au niveau du FICHIER, disent tous « je ne sais pas ».
    #[test]
    fn every_relation_check_is_unverifiable_from_a_file() {
        use crate::notes::FileInfo;

        let file_info = FileInfo {
            path: "src/lib.rs".into(),
            functions: Vec::new(),
            structs: Vec::new(),
            symbols: Vec::new(),
            imports: Vec::new(),
        };
        for check in [
            AssertionCheckType::DependsOn,
            AssertionCheckType::Calls,
            AssertionCheckType::NoCalls,
            AssertionCheckType::Implements,
        ] {
            let note = a_belief(check.clone(), "function:main", serde_json::json!({}));
            let result = crate::notes::lifecycle::NoteLifecycleManager::new()
                .verify_assertion(&note, &file_info);
            assert!(
                !result.passed,
                "{check:?} ne peut pas être « vrai » depuis un fichier"
            );
            assert!(
                result.message.contains("graphe"),
                "{check:?} : {}",
                result.message
            );
        }
    }

    /// `is_unverifiable` distingue « je ne sais pas » de « c'est faux ».
    #[test]
    fn an_unverifiable_result_is_told_apart_from_a_failure() {
        assert!(Verdict::Unverifiable("?".into())
            .to_result()
            .is_unverifiable());
        assert!(!Verdict::Fails("non".into()).to_result().is_unverifiable());
        assert!(!Verdict::Holds("oui".into()).to_result().is_unverifiable());
    }

    // ---------------------------------------------------------------------------------
    // T7 — la révision : se rendre compte qu'une croyance tenue est devenue fausse.
    // ---------------------------------------------------------------------------------

    /// Une croyance qui a TENU, puis que le monde démentit, avec `Block` : elle est
    /// RÉVISÉE (obsolete), et la raison est écrite sur la note — pas seulement comptée.
    #[tokio::test]
    async fn a_block_refutation_on_drift_revises_the_belief_and_records_why() {
        let mut note = a_belief(
            AssertionCheckType::Exists,
            "function:helper",
            serde_json::Value::Null,
        );
        if let Some(rule) = note.assertion_rule.as_mut() {
            rule.on_violation = ViolationAction::Block;
        }
        // Elle AVAIT tenu : c'est ce qui distingue une dérive d'une règle mal écrite.
        note.last_assertion_result = Some(AssertionResult::passed("helper existe"));
        let graph = seeded(&note).await;

        // Le monde change : la fonction disparaît.
        let report = reverify(&graph, 10).await.unwrap();

        assert_eq!(report.refuted, 1);
        assert_eq!(report.drifted, 1, "tenue puis démentie = une dérive");
        assert_eq!(report.revised, 1, "Block sur dérive révise");
        let stored = graph.notes.read().await.get(&note.id).cloned().unwrap();
        assert_eq!(stored.status, NoteStatus::Obsolete, "la croyance tombe");
        let reason = stored
            .revision_reason
            .as_deref()
            .expect("la raison est écrite sur la note, pas seulement journalisée");
        assert!(
            reason.contains("dérive") && reason.contains("helper"),
            "la raison dit quoi et pourquoi : {reason}"
        );
    }

    /// `Block` sur une assertion qui n'a JAMAIS tenu n'efface rien : c'est une règle mal
    /// écrite, pas une croyance démentie. Elle est signalée, pas révisée.
    #[tokio::test]
    async fn a_block_refutation_without_drift_flags_instead_of_erasing() {
        let mut note = a_belief(
            AssertionCheckType::Exists,
            "function:never_there",
            serde_json::Value::Null,
        );
        if let Some(rule) = note.assertion_rule.as_mut() {
            rule.on_violation = ViolationAction::Block;
        }
        // Aucun `last_assertion_result` : elle n'a jamais tenu.
        let graph = seeded(&note).await;

        let report = reverify(&graph, 10).await.unwrap();

        assert_eq!(report.drifted, 0);
        assert_eq!(report.revised, 0, "pas de dérive, pas de révision");
        assert_eq!(report.flagged, 1);
        let stored = graph.notes.read().await.get(&note.id).cloned().unwrap();
        assert_eq!(stored.status, NoteStatus::NeedsReview);
        assert!(stored
            .revision_reason
            .as_deref()
            .unwrap_or_default()
            .contains("jamais tenue"));
    }

    /// « Je ne sais pas » ne révise JAMAIS, même sous `Block` : on ne casse pas une
    /// croyance parce qu'on ne sait pas la contrôler.
    #[tokio::test]
    async fn an_unverifiable_verdict_never_revises_a_belief() {
        let mut note = a_belief(
            AssertionCheckType::Exists,
            "planete:inconnue",
            serde_json::Value::Null,
        );
        if let Some(rule) = note.assertion_rule.as_mut() {
            rule.on_violation = ViolationAction::Block;
        }
        note.last_assertion_result = Some(AssertionResult::passed("elle avait tenu"));
        let graph = seeded(&note).await;

        let report = reverify(&graph, 10).await.unwrap();

        assert_eq!(report.unverifiable, 1);
        assert_eq!(report.revised, 0);
        assert_eq!(report.flagged, 0);
        let stored = graph.notes.read().await.get(&note.id).cloned().unwrap();
        assert_eq!(
            stored.status,
            NoteStatus::Active,
            "un type de cible inconnu ne casse rien"
        );
        assert!(stored.revision_reason.is_none());
    }

    /// Une note seulement SIGNALÉE qui tient de nouveau redevient active et perd sa
    /// raison : un doute levé ne doit pas rester affiché.
    #[tokio::test]
    async fn a_flagged_belief_that_holds_again_is_healed() {
        let mut note = a_belief(
            AssertionCheckType::Exists,
            "function:helper",
            serde_json::Value::Null,
        );
        note.status = NoteStatus::NeedsReview;
        note.revision_reason = Some("à revoir : une ancienne réfutation".into());
        let graph = seeded(&note).await;
        graph
            .belief_entities
            .write()
            .await
            .insert(("function".into(), "helper".into()));

        let report = reverify(&graph, 10).await.unwrap();

        assert_eq!(report.held, 1);
        assert_eq!(report.healed, 1, "le doute est levé, et compté");
        let stored = graph.notes.read().await.get(&note.id).cloned().unwrap();
        assert_eq!(stored.status, NoteStatus::Active);
        assert!(
            stored.revision_reason.is_none(),
            "la raison d'un doute levé ne reste pas collée à la note"
        );
    }

    /// Une note RÉVISÉE n'est jamais ressuscitée par une passe, même si son assertion
    /// tient de nouveau : la remplacer est une décision humaine.
    #[tokio::test]
    async fn a_revised_belief_is_never_resurrected_by_a_pass() {
        let mut note = a_belief(
            AssertionCheckType::Exists,
            "function:helper",
            serde_json::Value::Null,
        );
        note.status = NoteStatus::Obsolete;
        note.revision_reason = Some("révisée sur dérive".into());
        let graph = seeded(&note).await;
        graph
            .belief_entities
            .write()
            .await
            .insert(("function".into(), "helper".into()));

        let report = reverify(&graph, 10).await.unwrap();

        assert_eq!(report.held, 1);
        assert_eq!(report.healed, 0);
        let stored = graph.notes.read().await.get(&note.id).cloned().unwrap();
        assert_eq!(
            stored.status,
            NoteStatus::Obsolete,
            "une passe ne décide pas de remplacer une croyance révisée"
        );
    }

    // ---------------------------------------------------------------------------------
    // La PORTÉE : `Function.name` est ambigu entre projets.
    // ---------------------------------------------------------------------------------

    /// Une croyance est jugée DANS SON PROJET. Deux projets peuvent avoir une fonction du
    /// même nom ; se vérifier contre l'homonyme de l'autre rendrait un verdict faux, et
    /// sous `Block`, effacerait une croyance juste.
    #[tokio::test]
    async fn a_belief_is_judged_within_its_own_project() {
        let here = Uuid::new_v4();
        let elsewhere = Uuid::new_v4();

        let mut note = a_belief(
            AssertionCheckType::Exists,
            "function:helper",
            serde_json::Value::Null,
        );
        note.project_id = Some(here);
        let graph = seeded(&note).await;
        project(&graph, here, true).await;
        graph
            .belief_entities
            .write()
            .await
            .insert(("function".into(), "helper".into()));

        // L'homonyme appartient à un AUTRE projet : la croyance est réfutée.
        graph
            .belief_entity_project
            .write()
            .await
            .insert(("function".into(), "helper".into()), Some(elsewhere));
        let verdict = verify(&graph, &note).await.unwrap();
        assert!(
            verdict.is_refuted(),
            "la fonction du même nom est ailleurs, donc elle n'est pas ici : {verdict:?}"
        );

        // La même entité, dans SON projet : la croyance tient de nouveau.
        graph
            .belief_entity_project
            .write()
            .await
            .insert(("function".into(), "helper".into()), Some(here));
        let verdict = verify(&graph, &note).await.unwrap();
        assert!(
            matches!(verdict, Verdict::Holds(_)),
            "dans son propre projet, elle existe : {verdict:?}"
        );
    }

    /// Une croyance SANS projet garde la portée globale : on ne lui invente pas un
    /// périmètre, et l'entité d'un projet quelconque la satisfait.
    #[tokio::test]
    async fn a_belief_without_a_project_stays_global() {
        let mut note = a_belief(
            AssertionCheckType::Exists,
            "function:helper",
            serde_json::Value::Null,
        );
        note.project_id = None;
        let graph = seeded(&note).await;
        graph
            .belief_entities
            .write()
            .await
            .insert(("function".into(), "helper".into()));
        graph
            .belief_entity_project
            .write()
            .await
            .insert(("function".into(), "helper".into()), Some(Uuid::new_v4()));

        assert!(
            matches!(verify(&graph, &note).await.unwrap(), Verdict::Holds(_)),
            "sans projet connu, la portée est globale"
        );
    }

    /// La portée borne aussi les LIENS : une arête entre deux entités de projets différents
    /// ne répond pas à une croyance d'un troisième projet.
    #[tokio::test]
    async fn a_link_is_judged_within_the_project_of_both_ends() {
        let here = Uuid::new_v4();
        let mut note = a_belief(
            AssertionCheckType::Calls,
            "function:main",
            serde_json::json!({"to": "function:helper"}),
        );
        note.project_id = Some(here);
        let graph = seeded(&note).await;
        project(&graph, here, true).await;
        graph.belief_links.write().await.insert((
            "function".into(),
            "main".into(),
            "CALLS".into(),
            "function".into(),
            "helper".into(),
        ));

        // Les deux bouts sont dans un autre projet : l'arête n'est pas dans le périmètre.
        graph
            .belief_entity_project
            .write()
            .await
            .insert(("function".into(), "main".into()), Some(Uuid::new_v4()));
        graph
            .belief_entity_project
            .write()
            .await
            .insert(("function".into(), "helper".into()), Some(Uuid::new_v4()));
        assert!(
            verify(&graph, &note).await.unwrap().is_refuted(),
            "une arête d'un autre projet ne prouve rien ici"
        );
    }

    /// Un projet qui n'a JAMAIS synchronisé son code ne peut pas réfuter une croyance
    /// fondée sur une absence : « absent du graphe » y veut dire « pas encore indexé »,
    /// pas « n'existe pas ». La croyance est donc invérifiable — pas réfutée, donc pas
    /// effacée sous `Block` pour une question de calendrier.
    #[tokio::test]
    async fn an_unsynced_project_cannot_refute_a_belief_on_absence() {
        let here = Uuid::new_v4();
        let mut note = a_belief(
            AssertionCheckType::Exists,
            "function:helper",
            serde_json::Value::Null,
        );
        note.project_id = Some(here);
        let graph = seeded(&note).await;
        // Le projet existe mais n'a jamais été synchronisé.
        project(&graph, here, false).await;

        let verdict = verify(&graph, &note).await.unwrap();
        assert!(
            is_unverifiable(&verdict),
            "une absence sur un projet non synchronisé n'est pas une réfutation : {verdict:?}"
        );

        // Une fois le code synchronisé, la même absence devient une vraie réfutation.
        graph
            .projects
            .write()
            .await
            .get_mut(&here)
            .unwrap()
            .last_synced = Some(chrono::Utc::now());
        let verdict = verify(&graph, &note).await.unwrap();
        assert!(
            verdict.is_refuted(),
            "après synchro, « absent » veut dire « n'existe pas » : {verdict:?}"
        );
    }

    /// Une croyance dont la lecture ÉCHOUE ne doit pas rendre muettes les suivantes.
    /// Avec un `?` dans la boucle, une panne sur la première laissait les autres non
    /// vérifiées — et le rapport avait la forme d'une passe complète.
    #[tokio::test]
    async fn a_belief_that_cannot_be_checked_does_not_silence_the_others() {
        let fine = a_belief(
            AssertionCheckType::Exists,
            "function:fine",
            serde_json::Value::Null,
        );
        let broken = a_belief(
            AssertionCheckType::Exists,
            "function:boom",
            serde_json::Value::Null,
        );
        let graph = MockGraphStore::new();
        graph.create_note(&fine).await.unwrap();
        graph.create_note(&broken).await.unwrap();
        graph
            .belief_entities
            .write()
            .await
            .insert(("function".into(), "fine".into()));
        // La lecture de celle-ci échoue.
        graph
            .fail_belief_entities
            .write()
            .await
            .insert(("function".into(), "boom".into()));

        let report = reverify(&graph, 10).await.unwrap();

        assert_eq!(report.checked, 2, "les deux ont été tentées");
        assert_eq!(report.errored, 1, "l'échec est compté, pas avalé");
        assert_eq!(
            report.held, 1,
            "la croyance suivante a bien été vérifiée malgré la panne"
        );
    }

    /// Une note qui SE DÉCLARE croyance sans porter de procédure est listée quand même :
    /// elle est invérifiable, donc visible. C'est une dette de rédaction, pas un silence.
    /// (Mesuré le 07/11 sur l'instance vivante : 31 notes dans ce cas, qu'aucune passe ne
    /// regardait.)
    #[tokio::test]
    async fn a_belief_without_a_procedure_is_listed_and_unverifiable() {
        let dangling = Note::new(
            None,
            NoteType::Assertion,
            "je crois que le cache est purgé".to_string(),
            "api".to_string(),
        );
        assert!(dangling.assertion_rule.is_none(), "aucune procédure");
        let graph = seeded(&dangling).await;

        let listed = graph.list_assertion_notes(10).await.unwrap();
        assert!(
            listed.iter().any(|n| n.id == dangling.id),
            "une croyance sans procédure doit être VUE, pas ignorée"
        );
        assert!(
            is_unverifiable(&verify(&graph, &dangling).await.unwrap()),
            "et son verdict dit qu'aucune procédure n'est déclarée"
        );
    }
}
