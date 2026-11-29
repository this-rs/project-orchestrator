//! C03 — inventory and disposition manifest of the cognitive history of PO.
//!
//! A PURE, reusable fixture of the cognitive converter, separate from the business migrator
//! (`migrator/`): it takes a list of already-read source descriptors, decides a disposition for
//! each one by a versioned rule, and returns a deterministic manifest. It opens no store, reads
//! no user data, writes nothing, and is wired to no engine: the inventory it runs is
//! `docs/migration/COGNITIF-INVENTAIRE.md` (a test keeps both in step).
//!
//! # Three dispositions
//!
//! - [`Disposition::ImporterFidele`]: an authoritative fact the source proves, imported with its
//!   provenance;
//! - [`Disposition::ReconstruireDerive`]: a score, index or aggregate rebuilt from a faithful
//!   source, never copied. When that source is not proven present, the line is DOWNGRADED to
//!   read-only (`derive-sans-source-fidele`), never rebuilt from a guess;
//! - [`Disposition::ConserverLectureSeule`]: kept readable, never converted: what cannot be
//!   attributed, the decisions of the old engine, ambiguous duplicates, and every type no rule
//!   names (a new type is read-only until a rule exists, it is never dropped or imported).
//!
//! # What this module never does
//!
//! It never makes a native engram out of a historical association: a line carries no native id,
//! `promotion_native` is always `false`, and a numeric id equal to a native `NodeId` changes
//! nothing. An aggregated synapse is never a causal event. A routing decision of the old engine
//! is a trace: it feeds no learning and promotes no A/B result.
//!
//! # Idempotence
//!
//! The key of a line is `sha256` of the JSON array `[ENCODAGE_CLE, source, version, type, id,
//! workspace, projet]`, an absent workspace or project being JSON `null` (never a string, so it
//! cannot meet a value spelled the same). No field is joined by a separator. The same key with the
//! same content is one line (a replay yields the same manifest, byte for byte); the same key with
//! a different content refuses by name.

use std::collections::BTreeMap;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Version of the manifest layout.
pub const SCHEMA_VERSION: u32 = 2;
/// Version of the key encoding: a JSON array of the tuple, `null` for an absent option. A change
/// of the encoding changes every key, so it is a new version, never an edit.
pub const ENCODAGE_CLE: &str = "c03-cle-v1";
/// Version of the rule set below; bump it with any change of a rule.
pub const REGLES_VERSION: &str = "c03-regles-v1";

/// What the converter does with a datum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Disposition {
    /// Import the authoritative fact, with provenance.
    ImporterFidele,
    /// Rebuild the derived value from a faithful source; never copy it.
    ReconstruireDerive,
    /// Keep readable; never converted.
    ConserverLectureSeule,
}

/// One rule of the inventory. The fields are the documented table (`COGNITIF-INVENTAIRE.md`);
/// only `id` is read by code, hence the allowance until a reader (D03 junction) uses the rest.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub struct Regle {
    /// Stable identifier, quoted by the document and by every manifest line.
    pub id: &'static str,
    /// The `type` of a source descriptor it applies to.
    pub type_source: &'static str,
    /// Where the datum lives today (label / edge / module).
    pub emplacement: &'static str,
    /// Who is authoritative for it.
    pub autorite: &'static str,
    /// Version of the source schema the rule was read against.
    pub version_source: &'static str,
    /// The scope the key and the isolation use.
    pub scope: &'static str,
    /// The disposition when the condition holds.
    pub disposition: Disposition,
    /// The attribute-level condition, in words (the code is [`classer`]).
    pub condition: &'static str,
}

const V: &str = "po@4a2e1b0f";

/// The inventory, one rule per class of datum. Order is the order of the document.
pub const REGLES: &[Regle] = &[
    Regle { id: "syn-coactivation-attribuee", type_source: "synapse", emplacement: "(:Note|:Decision)-[:SYNAPSE {source:'coactivation'}]->(…) — obrain/synapse.rs", autorite: "PO (coactivate_session, AccountableProvenance)", version_source: V, scope: "workspace/projet de la note source", disposition: Disposition::ImporterFidele, condition: "source=coactivation, rule+measure+at présents, membres typés par UUID" },
    Regle { id: "syn-cosine", type_source: "synapse", emplacement: "[:SYNAPSE {source:'cosine'}] — obrain/synapse.rs create_synapses", autorite: "dérivé des embeddings de notes (non relisibles sur obrain)", version_source: V, scope: "projet", disposition: Disposition::ReconstruireDerive, condition: "source=cosine ET embeddings fidèles prouvés ; sinon lecture seule" },
    Regle { id: "syn-ambigue", type_source: "synapse", emplacement: "[:SYNAPSE] sans provenance, source absente/inconnue, arête parallèle, ou membre désigné par un id numérique", autorite: "aucune attribuable", version_source: V, scope: "projet", disposition: Disposition::ConserverLectureSeule, condition: "toute synapse que les deux règles ci-dessus ne prouvent pas" },
    Regle { id: "syn-oubliee", type_source: "synapse_forgotten", emplacement: "[:FORGOTTEN] — obrain/memoire.rs (archive, forgotten_at, forgotten_reason)", autorite: "décision de l'ancien moteur d'oubli", version_source: V, scope: "projet", disposition: Disposition::ConserverLectureSeule, condition: "toujours" },
    Regle { id: "note-activation", type_source: "note_activation", emplacement: "Note.last_activated, reactivation_count, last_reinforced_at — obrain/synapse.rs", autorite: "PO (boost_energy, track_reactivation)", version_source: V, scope: "projet de la note", disposition: Disposition::ImporterFidele, condition: "horodatage lisible (3 formes de date)" },
    Regle { id: "note-energie", type_source: "note_energy", emplacement: "Note.energy, energy_updated_at — update_energy_scores", autorite: "dérivé de last_activated et de la demi-vie", version_source: V, scope: "projet de la note", disposition: Disposition::ReconstruireDerive, condition: "note-activation importée ; la valeur stockée n'est jamais copiée" },
    Regle { id: "note-cicatrice", type_source: "note_scar", emplacement: "Note|Decision.scar_intensity — apply_scars, heal_scars", autorite: "PO (pénalité à ne pas perdre, O-COG)", version_source: V, scope: "projet", disposition: Disposition::ImporterFidele, condition: "valeur finie dans [0,1]" },
    Regle { id: "note-auto-observee", type_source: "note_auto_observed", emplacement: "Note créée par system/observation-detector ou system/rfc-detector — memoire.rs", autorite: "heuristique, non confirmée par une personne", version_source: V, scope: "projet", disposition: Disposition::ConserverLectureSeule, condition: "toujours (aucune promotion en observation native)" },
    Regle { id: "horloge-maintenance", type_source: "deep_maintenance_clock", emplacement: "Project.last_deep_maintenance_at — synapse.rs", autorite: "PO", version_source: V, scope: "projet", disposition: Disposition::ImporterFidele, condition: "date lisible" },
    Regle { id: "bras-routage", type_source: "routing_arm", emplacement: "(:RoutingArm {alpha,beta,n,cost_*,latency_*}) — obrain/analytics.rs, cognitive/store.rs", autorite: "pli du journal de décisions (γ=1 en production)", version_source: V, scope: "workspace/projet de la classe de travail", disposition: Disposition::ReconstruireDerive, condition: "journal de décisions complet depuis la création du bras ; sinon lecture seule" },
    Regle { id: "decision-routage", type_source: "routing_decision", emplacement: "(:RoutingDecision {json}) — CognitiveDecision (signature, chosen, used, outcome, arms_snapshot, stage)", autorite: "ancien moteur de routage", version_source: V, scope: "session/tâche/run", disposition: Disposition::ConserverLectureSeule, condition: "toujours : trace, ni apprentissage ni promotion du résultat A/B" },
    Regle { id: "segment-conversation", type_source: "conversation_segment", emplacement: "(:ConversationSegment|:ConversationBoundary {json}) — neo4j/segment.rs ; aucun port obrain", autorite: "dérivé d'observations non persistées", version_source: V, scope: "conversation", disposition: Disposition::ConserverLectureSeule, condition: "toujours : la source (Observation par tour) n'est pas conservée, rien à reconstruire" },
    Regle { id: "type-inconnu", type_source: "*", emplacement: "tout type sans règle", autorite: "aucune", version_source: V, scope: "tel que déclaré", disposition: Disposition::ConserverLectureSeule, condition: "défaut sûr" },
];

/// A source datum, as an inventory step has read it. Carries identity and attributes, never a
/// payload copy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntreeSource {
    /// Which store it was read from (`po-neo4j`, `po-obrain`, …).
    pub source: String,
    /// Schema version of that source.
    pub version: String,
    /// Class of datum (a [`Regle::type_source`]).
    pub type_: String,
    /// Identifier in the source (kept as text: `0007` stays `0007`).
    pub id: String,
    /// Workspace, when known.
    #[serde(default)]
    pub workspace: Option<String>,
    /// Project, when known.
    #[serde(default)]
    pub projet: Option<String>,
    /// Attributes the rule reads (all text; ordered, so the hash is stable).
    #[serde(default)]
    pub attributs: BTreeMap<String, String>,
}

/// The scope of a datum. An absent part is `None`, which is NOT any string.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Scope {
    /// Workspace, when known.
    pub workspace: Option<String>,
    /// Project, when known.
    pub projet: Option<String>,
}

/// One line of the manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LigneManifeste {
    /// Idempotent key.
    pub cle: String,
    /// Hash of the attributes.
    pub hash: String,
    /// Source, type, scope, copied for reading.
    pub source: String,
    /// Class of datum.
    pub type_: String,
    /// Structured scope; an absent part stays `None`.
    pub scope: Scope,
    /// Rule applied.
    pub regle: String,
    /// Version of the rule set.
    pub regles_version: String,
    /// The decision.
    pub disposition: Disposition,
    /// Why, in one sentence.
    pub raison: String,
    /// Always `false`: no historical datum becomes a native engram by this converter.
    pub promotion_native: bool,
}

/// The manifest of a dry conversion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifeste {
    /// Layout version.
    pub schema_version: u32,
    /// Version of the key encoding ([`ENCODAGE_CLE`]).
    pub encodage_cle: String,
    /// Rule set version.
    pub regles_version: String,
    /// Lines, sorted by key.
    pub lignes: Vec<LigneManifeste>,
    /// Counts by the JSON array `[disposition, type, scope]` (structured, no separator).
    pub comptes: BTreeMap<String, u64>,
    /// Hash of the lines, in order.
    pub empreinte: String,
}

fn sha(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
}

fn vrai(e: &EntreeSource, k: &str) -> bool {
    e.attributs.get(k).is_some_and(|v| v == "true")
}

fn present(e: &EntreeSource, k: &str) -> bool {
    e.attributs.get(k).is_some_and(|v| !v.trim().is_empty())
}

/// The rule and the disposition of one datum.
pub fn classer(e: &EntreeSource) -> (&'static str, Disposition, String) {
    use Disposition::*;
    let ro = |r, why: &str| (r, ConserverLectureSeule, why.to_owned());
    match e.type_.as_str() {
        "synapse" => {
            if vrai(e, "membre_id_numerique") || vrai(e, "arete_parallele") {
                return ro(
                    "syn-ambigue",
                    "association historique ambiguë (membre numérique ou arête parallèle)",
                );
            }
            match e.attributs.get("source").map(String::as_str) {
                Some("coactivation") if present(e, "rule") && present(e, "measure") && present(e, "at") => (
                    "syn-coactivation-attribuee",
                    ImporterFidele,
                    "agrégat attribué : importé comme synapse historique, jamais comme événement causal".into(),
                ),
                Some("cosine") if vrai(e, "embeddings_fideles") => {
                    ("syn-cosine", ReconstruireDerive, "dérivé reconstruit depuis des embeddings fidèles".into())
                }
                Some("cosine") => ro("syn-cosine", "derive-sans-source-fidele : embeddings non prouvés, conservée en lecture seule"),
                _ => ro("syn-ambigue", "provenance absente ou inconnue"),
            }
        }
        "synapse_forgotten" => ro("syn-oubliee", "archive de l'ancien moteur d'oubli"),
        "note_activation" if present(e, "last_activated") => (
            "note-activation",
            ImporterFidele,
            "fait horodaté de PO".into(),
        ),
        "note_activation" => ro(
            "type-inconnu",
            "horodatage absent : rien à importer fidèlement",
        ),
        "note_energy" if vrai(e, "activation_importee") => (
            "note-energie",
            ReconstruireDerive,
            "recalculée depuis l'activation importée".into(),
        ),
        "note_energy" => ro(
            "note-energie",
            "derive-sans-source-fidele : activation non importée",
        ),
        "note_scar" => match e
            .attributs
            .get("scar_intensity")
            .and_then(|v| v.parse::<f64>().ok())
        {
            Some(v) if v.is_finite() && (0.0..=1.0).contains(&v) => (
                "note-cicatrice",
                ImporterFidele,
                "pénalité de PO conservée".into(),
            ),
            _ => ro("note-cicatrice", "valeur absente ou hors [0,1]"),
        },
        "note_auto_observed" => ro(
            "note-auto-observee",
            "écrite par une heuristique, non confirmée",
        ),
        "deep_maintenance_clock" if present(e, "last_deep_maintenance_at") => {
            ("horloge-maintenance", ImporterFidele, "date de PO".into())
        }
        "deep_maintenance_clock" => ro("type-inconnu", "date absente"),
        "routing_arm" if vrai(e, "journal_complet") => (
            "bras-routage",
            ReconstruireDerive,
            "pli du journal complet".into(),
        ),
        "routing_arm" => ro(
            "bras-routage",
            "derive-sans-source-fidele : journal incomplet",
        ),
        "routing_decision" => ro(
            "decision-routage",
            "trace de l'ancien moteur, aucun apprentissage",
        ),
        "conversation_segment" | "conversation_boundary" => ro(
            "segment-conversation",
            "observations sources non conservées",
        ),
        _ => ro("type-inconnu", "aucune règle : défaut sûr"),
    }
}

/// Inventory a list of source data into a manifest. Pure and deterministic.
pub fn inventorier(entrees: &[EntreeSource]) -> Result<Manifeste> {
    let mut lignes: BTreeMap<String, LigneManifeste> = BTreeMap::new();
    for e in entrees {
        let scope = Scope {
            workspace: e.workspace.clone(),
            projet: e.projet.clone(),
        };
        let cle = sha(&serde_json::to_string(&(
            ENCODAGE_CLE,
            &e.source,
            &e.version,
            &e.type_,
            &e.id,
            &scope.workspace,
            &scope.projet,
        ))?);
        let hash = sha(&serde_json::to_string(&e.attributs)?);
        let (regle, mut disposition, mut raison) = classer(e);
        if e.workspace.is_none() || e.projet.is_none() {
            disposition = Disposition::ConserverLectureSeule;
            raison = format!("scope incomplet ; {raison}");
        }
        let ligne = LigneManifeste {
            cle: cle.clone(),
            hash,
            source: e.source.clone(),
            type_: e.type_.clone(),
            scope,
            regle: regle.to_owned(),
            regles_version: REGLES_VERSION.to_owned(),
            disposition,
            raison,
            promotion_native: false,
        };
        match lignes.get(&cle) {
            Some(deja) if deja.hash != ligne.hash => {
                bail!(
                    "clé {cle} ({} {}) : deux contenus différents, refusé",
                    e.type_,
                    e.id
                )
            }
            Some(_) => {}
            None => {
                lignes.insert(cle, ligne);
            }
        }
    }
    let lignes: Vec<LigneManifeste> = lignes.into_values().collect();
    let mut comptes = BTreeMap::new();
    for l in &lignes {
        let d = serde_json::to_string(&l.disposition)?;
        *comptes
            .entry(serde_json::to_string(&(
                d.trim_matches('"'),
                &l.type_,
                &l.scope,
            ))?)
            .or_insert(0) += 1;
    }
    let empreinte = sha(&serde_json::to_string(&lignes)?);
    Ok(Manifeste {
        schema_version: SCHEMA_VERSION,
        encodage_cle: ENCODAGE_CLE.to_owned(),
        regles_version: REGLES_VERSION.to_owned(),
        lignes,
        comptes,
        empreinte,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(type_: &str, id: &str, attrs: &[(&str, &str)]) -> EntreeSource {
        EntreeSource {
            source: "po-fixture".into(),
            version: "v1".into(),
            type_: type_.into(),
            id: id.into(),
            workspace: Some("ws".into()),
            projet: Some("p".into()),
            attributs: attrs
                .iter()
                .map(|(k, v)| ((*k).into(), (*v).into()))
                .collect(),
        }
    }

    fn temoin() -> Vec<EntreeSource> {
        vec![
            e(
                "synapse",
                "n1->n2",
                &[
                    ("source", "coactivation"),
                    ("rule", "r"),
                    ("measure", "m"),
                    ("at", "2026-01-01T00:00:00Z"),
                    ("weight", "0.4"),
                ],
            ),
            e(
                "note_energy",
                "n1",
                &[("activation_importee", "true"), ("energy", "0.7")],
            ),
            e(
                "synapse",
                "42->43",
                &[("membre_id_numerique", "true"), ("weight", "0.9")],
            ),
        ]
    }

    #[test]
    fn the_witness_has_one_faithful_one_derived_one_ambiguous() {
        let m = inventorier(&temoin()).unwrap();
        let par: BTreeMap<_, _> = m
            .lignes
            .iter()
            .map(|l| (l.regle.as_str(), l.disposition))
            .collect();
        assert_eq!(
            par["syn-coactivation-attribuee"],
            Disposition::ImporterFidele
        );
        assert_eq!(par["note-energie"], Disposition::ReconstruireDerive);
        assert_eq!(par["syn-ambigue"], Disposition::ConserverLectureSeule);
        assert!(m.lignes.iter().all(|l| !l.promotion_native));
    }

    #[test]
    fn a_replay_yields_the_same_manifest_byte_for_byte() {
        let a = inventorier(&temoin()).unwrap();
        let mut doublee = temoin();
        doublee.extend(temoin());
        doublee.reverse();
        let b = inventorier(&doublee).unwrap();
        assert_eq!(
            serde_json::to_string(&a).unwrap(),
            serde_json::to_string(&b).unwrap()
        );
        assert_eq!(a.lignes.len(), 3);
    }

    #[test]
    fn a_numeric_id_equal_to_a_native_id_promotes_nothing() {
        // The historical association "42->43" stays read-only whatever native ids exist.
        let m = inventorier(&[e("synapse", "42", &[("membre_id_numerique", "true")])]).unwrap();
        assert_eq!(m.lignes[0].disposition, Disposition::ConserverLectureSeule);
        assert!(!m.lignes[0].promotion_native);
    }

    #[test]
    fn a_derived_without_faithful_source_is_downgraded_never_rebuilt() {
        for x in [
            e("synapse", "a", &[("source", "cosine")]),
            e("note_energy", "n", &[]),
            e("routing_arm", "arm", &[]),
        ] {
            let m = inventorier(&[x]).unwrap();
            assert_eq!(m.lignes[0].disposition, Disposition::ConserverLectureSeule);
            assert!(m.lignes[0].raison.contains("derive-sans-source-fidele"));
        }
        let ok = inventorier(&[e("routing_arm", "arm", &[("journal_complet", "true")])]).unwrap();
        assert_eq!(ok.lignes[0].disposition, Disposition::ReconstruireDerive);
    }

    #[test]
    fn same_key_different_content_refuses() {
        let mut b = temoin()[0].clone();
        b.attributs.insert("weight".into(), "0.5".into());
        let mut v = temoin();
        v.push(b);
        assert!(inventorier(&v).is_err());
    }

    #[test]
    fn unknown_type_and_missing_scope_are_read_only_not_dropped() {
        let mut sans = e("note_scar", "n", &[("scar_intensity", "0.2")]);
        sans.projet = None;
        let m = inventorier(&[e("inconnu", "x", &[]), sans]).unwrap();
        assert_eq!(m.lignes.len(), 2);
        assert!(m
            .lignes
            .iter()
            .all(|l| l.disposition == Disposition::ConserverLectureSeule));
    }

    fn cle(x: &EntreeSource) -> String {
        inventorier(std::slice::from_ref(x)).unwrap().lignes[0]
            .cle
            .clone()
    }

    /// The v1 key preimage, as the first candidate (`94fa75f3`) built it: fields joined by `|`,
    /// scope as `workspace/projet` with `∅` for an absent part. Kept ONLY to prove the collision:
    /// nothing reads it, and no v1 manifest was ever produced.
    fn preimage_v1(e: &EntreeSource) -> String {
        let scope = format!(
            "{}/{}",
            e.workspace.as_deref().unwrap_or("∅"),
            e.projet.as_deref().unwrap_or("∅")
        );
        format!("{}|{}|{}|{}|{}", e.source, e.version, e.type_, e.id, scope)
    }

    fn avec(source: &str, version: &str, ws: Option<&str>, projet: Option<&str>) -> EntreeSource {
        let mut x = e("synapse", "1", &[]);
        x.source = source.into();
        x.version = version.into();
        x.workspace = ws.map(Into::into);
        x.projet = projet.map(Into::into);
        x
    }

    /// Proves, for a pair, that the v1 preimages are EQUAL (so v1 gave one key to two identities)
    /// and that the v2 keys differ (so both lines are kept).
    fn prouve_collision_v1_separee_en_v2(a: EntreeSource, b: EntreeSource) {
        assert_ne!(a, b, "two different identities");
        assert_eq!(preimage_v1(&a), preimage_v1(&b), "v1 preimages are equal");
        assert_eq!(
            sha(&preimage_v1(&a)),
            sha(&preimage_v1(&b)),
            "so is the v1 key"
        );
        assert_ne!(cle(&a), cle(&b), "the v2 keys differ");
        assert_eq!(inventorier(&[a, b]).unwrap().lignes.len(), 2);
    }

    #[test]
    fn source_and_version_with_a_pipe_collided_in_v1_and_are_separated_in_v2() {
        // (source, version) = ("s|x", "y") against ("s", "x|y"), everything else equal.
        prouve_collision_v1_separee_en_v2(
            avec("s|x", "y", Some("ws"), Some("p")),
            avec("s", "x|y", Some("ws"), Some("p")),
        );
    }

    #[test]
    fn a_slash_in_the_scope_collided_in_v1_and_is_separated_in_v2() {
        prouve_collision_v1_separee_en_v2(
            avec("s", "v1", Some("a/b"), Some("c")),
            avec("s", "v1", Some("a"), Some("b/c")),
        );
    }

    #[test]
    fn an_absent_scope_part_collided_with_its_symbol_in_v1_and_is_separated_in_v2() {
        prouve_collision_v1_separee_en_v2(
            avec("s", "v1", None, Some("p")),
            avec("s", "v1", Some("∅"), Some("p")),
        );
        prouve_collision_v1_separee_en_v2(
            avec("s", "v1", Some("w"), None),
            avec("s", "v1", Some("w"), Some("∅")),
        );
    }

    #[test]
    fn the_first_witness_pair_did_not_collide_in_v1() {
        // (source "s", id "x|y") against (source "s|x", id "y"): the version sits between
        // source and id, so the v1 preimages differ. That pair proved nothing; the
        // (source, version) pair above is the real counter-example.
        let mut a = e("synapse", "x|y", &[]);
        a.source = "s".into();
        let mut b = e("synapse", "y", &[]);
        b.source = "s|x".into();
        assert_ne!(preimage_v1(&a), preimage_v1(&b));
        assert_ne!(cle(&a), cle(&b));
    }

    #[test]
    fn an_absent_scope_is_not_a_value_spelled_the_same() {
        let mut absent = e("synapse", "1", &[]);
        absent.workspace = None;
        let mut litteral = e("synapse", "1", &[]);
        litteral.workspace = Some("∅".into());
        assert_ne!(cle(&absent), cle(&litteral));
        let m = inventorier(&[absent, litteral]).unwrap();
        assert_eq!(m.lignes.len(), 2);
        // The grouping key keeps them apart too.
        assert_eq!(m.comptes.len(), 2);
    }

    #[test]
    fn the_same_tuple_replays_to_the_same_key_and_the_encoding_is_versioned() {
        let x = e("synapse", "x|y", &[("k", "v")]);
        assert_eq!(cle(&x), cle(&x.clone()));
        let m = inventorier(&[x]).unwrap();
        assert_eq!(m.encodage_cle, ENCODAGE_CLE);
        assert_eq!(m.schema_version, SCHEMA_VERSION);
    }

    #[test]
    fn a_weight_is_kept_as_its_exact_text_and_distinguishes_neighbouring_f64() {
        // C03 carries no parsed weight and no q16 projection: the source text is hashed as is,
        // so two f64 that differ by one ulp are two different contents (same key, refused).
        let a = e("synapse", "n1->n2", &[("weight", "0.1")]);
        let b = e("synapse", "n1->n2", &[("weight", "0.10000000000000002")]);
        assert!(inventorier(&[a.clone(), b.clone()]).is_err());
        assert_ne!(
            inventorier(&[a]).unwrap().lignes[0].hash,
            inventorier(&[b]).unwrap().lignes[0].hash
        );
    }

    #[test]
    fn id_text_is_kept_as_text() {
        let a = inventorier(&[e("routing_decision", "0007", &[])]).unwrap();
        let b = inventorier(&[e("routing_decision", "7", &[])]).unwrap();
        assert_ne!(a.lignes[0].cle, b.lignes[0].cle);
    }

    #[test]
    fn every_rule_is_unique_and_quoted_by_the_document() {
        let doc = include_str!("../../docs/migration/COGNITIF-INVENTAIRE.md");
        let mut vus = std::collections::BTreeSet::new();
        for r in REGLES {
            assert!(vus.insert(r.id), "règle en double : {}", r.id);
            assert!(
                doc.contains(&format!("`{}`", r.id)),
                "règle absente du document : {}",
                r.id
            );
        }
        assert!(doc.contains(REGLES_VERSION));
    }
}
