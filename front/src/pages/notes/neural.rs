//! Three server actions shared by the admin and note screens. Both React
//! services omit the tuning parameters. An empty JSON object is still a body.
use std::collections::HashSet;

use gloo_net::http::Method;
use leptos::prelude::*;
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::ui::{Sheet, use_notices};
use crate::{api, tr};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Global {
    Energy,
    Decay,
}

impl Global {
    fn title(self) -> String {
        match self {
            Self::Energy => tr!("front.neural.energy"),
            Self::Decay => tr!("front.neural.decay"),
        }
    }

    fn question(self) -> String {
        match self {
            Self::Energy => tr!("front.neural.energyQuestion"),
            Self::Decay => tr!("front.neural.decayQuestion"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Change {
    All(Global),
    Reinforce(Vec<Uuid>),
}

impl Change {
    // Preserve visible order. The server wires only the first distinct notes
    // up to its co-activation limit, although it boosts every selected note.
    fn selection(rows: &[(Uuid, Option<Uuid>)]) -> Option<Self> {
        let project = rows.first()?.1?;
        if rows.iter().any(|(_, id)| *id != Some(project)) {
            return None;
        }
        let mut seen = HashSet::new();
        let ids: Vec<_> = rows
            .iter()
            .map(|(id, _)| *id)
            .filter(|id| seen.insert(*id))
            .collect();
        (ids.len() >= 2).then_some(Self::Reinforce(ids))
    }

    fn request(&self) -> (&'static str, Value) {
        match self {
            // admin.updateEnergy (#9) and notes.updateEnergy (#45).
            Self::All(Global::Energy) => ("/api/notes/update-energy", json!({})),
            // admin.decayNeurons (#11) and notes.decaySynapses (#44).
            Self::All(Global::Decay) => ("/api/notes/neurons/decay", json!({})),
            // admin.reinforceNeurons (#10) and notes.reinforceNeurons (#43).
            Self::Reinforce(ids) => ("/api/notes/neurons/reinforce", json!({"note_ids": ids})),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Reply {
    Energy {
        notes_updated: usize,
        half_life_days: f64,
    },
    Decay {
        synapses_decayed: usize,
        synapses_pruned: usize,
        decay_amount: f64,
        prune_threshold: f64,
    },
    Reinforced {
        neurons_boosted: usize,
        synapses_reinforced: usize,
        notes_wired: usize,
        energy_boost: f64,
        synapse_boost: f64,
    },
}

impl Reply {
    fn matches(&self, change: &Change) -> bool {
        match (self, change) {
            (Self::Energy { half_life_days, .. }, Change::All(Global::Energy)) => {
                *half_life_days == 90.0
            }
            (
                Self::Decay {
                    decay_amount,
                    prune_threshold,
                    ..
                },
                Change::All(Global::Decay),
            ) => *decay_amount == 0.01 && *prune_threshold == 0.1,
            (
                Self::Reinforced {
                    neurons_boosted,
                    notes_wired,
                    energy_boost,
                    synapse_boost,
                    ..
                },
                Change::Reinforce(ids),
            ) => {
                *neurons_boosted == ids.len()
                    && (2..=ids.len()).contains(notes_wired)
                    && *energy_boost == 0.2
                    && *synapse_boost == 0.05
            }
            _ => false,
        }
    }

    fn result(&self) -> String {
        match self {
            Self::Energy {
                notes_updated,
                half_life_days,
            } => tr!(
                "front.neural.energyResult",
                n = notes_updated,
                days = half_life_days
            ),
            Self::Decay {
                synapses_decayed,
                synapses_pruned,
                ..
            } => tr!(
                "front.neural.decayResult",
                decayed = synapses_decayed,
                archived = synapses_pruned
            ),
            Self::Reinforced {
                neurons_boosted,
                synapses_reinforced,
                ..
            } => tr!(
                "front.neural.reinforced",
                boosted = neurons_boosted,
                synapses = synapses_reinforced
            ),
        }
    }
}

#[component]
pub(super) fn Maintenance(
    selected: Signal<Vec<(Uuid, Option<Uuid>)>>,
    refresh: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let pending = RwSignal::new(None::<Global>);
    let busy = RwSignal::new(false);
    let reinforcement = Memo::new(move |_| Change::selection(&selected.read()));
    let run = Callback::new(move |change: Change| {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        leptos::task::spawn_local(async move {
            let (path, body) = change.request();
            let reply = api::write::<Reply>(Method::POST, path, &body).await;
            if busy.is_disposed() {
                return;
            }
            match reply {
                Ok(result) if result.matches(&change) => notices.done(result.result()),
                Ok(_) => notices.but(tr!("front.neural.unexpected")),
                Err(reason) => notices.failed(reason.said()),
            }
            // Even a partially completed server operation can change the list.
            refresh.try_run(());
            busy.try_set(false);
        });
    });
    let reinforce = move |_| {
        if let Some(change) = reinforcement.get_untracked() {
            run.run(change);
        }
    };
    let close = Callback::new(move |()| pending.set(None));
    let confirm = move |operation: Global| {
        let submit = move |_| {
            if pending.get_untracked() == Some(operation) {
                close.run(());
                run.run(Change::All(operation));
            }
        };
        view! {
            <Sheet title=operation.title() on_close=close actions=move || view! {
                <button type="button" class="vw-bouton vw-bouton--fantome" on:click=move |_| close.run(())>
                    {tr!("ui.cancel")}
                </button>
                <button type="button" class="vw-bouton vw-bouton--danger" disabled=busy on:click=submit>
                    {operation.title()}
                </button>
            }>
                <p class="po-sheet-text">{tr!("front.neural.global")}</p>
                <p class="po-sheet-text">{operation.question()}</p>
            </Sheet>
        }
    };
    view! {
        <details class="po-group">
            <summary><h2>{tr!("front.neural.title")}</h2></summary>
            <div class="po-card">
                <button type="button" class="vw-bouton vw-bouton--petit"
                    disabled=move || busy.get() || reinforcement.read().is_none() on:click=reinforce>
                    {tr!("front.neural.reinforce")}
                </button>
                <p class="po-hint">{tr!("front.neural.selection")}</p>
                <p class="po-hint">{tr!("front.neural.global")}</p>
                <div class="po-row-facts">
                    <button type="button" class="vw-bouton vw-bouton--petit" disabled=busy
                        on:click=move |_| pending.set(Some(Global::Energy))>
                        {Global::Energy.title()}
                    </button>
                    <button type="button" class="vw-bouton vw-bouton--petit" disabled=busy
                        on:click=move |_| pending.set(Some(Global::Decay))>
                        {Global::Decay.title()}
                    </button>
                </div>
            </div>
        </details>
        {move || pending.get().map(confirm)}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_react_services_omit_overrides_for_global_actions() {
        let energy = Change::All(Global::Energy);
        let decay = Change::All(Global::Decay);
        assert_eq!(energy.request(), ("/api/notes/update-energy", json!({})));
        assert_eq!(decay.request(), ("/api/notes/neurons/decay", json!({})));
        let reply: Reply =
            serde_json::from_value(json!({"notes_updated":0,"half_life_days":90})).unwrap();
        assert!(reply.matches(&energy));
        assert!(!reply.matches(&decay));
        let reply: Reply = serde_json::from_value(json!({
            "synapses_decayed":4, "synapses_pruned":1, "decay_amount":0.01,"prune_threshold":0.1
        }))
        .unwrap();
        assert!(reply.matches(&decay));
        assert!(!reply.matches(&energy));
    }

    #[test]
    fn only_distinct_visible_notes_from_a_single_known_project() {
        let (a, b, p, q) = (
            Uuid::from_u128(2),
            Uuid::from_u128(1),
            Some(Uuid::from_u128(3)),
            Some(Uuid::from_u128(4)),
        );
        assert!(Change::selection(&[]).is_none());
        assert!(Change::selection(&[(a, p), (a, p)]).is_none());
        assert!(Change::selection(&[(a, None), (b, None)]).is_none());
        assert!(Change::selection(&[(a, p), (b, None)]).is_none());
        assert!(Change::selection(&[(a, p), (b, q)]).is_none());
        let change = Change::selection(&[(a, p), (b, p), (a, p)]).unwrap();
        assert_eq!(
            change.request(),
            ("/api/notes/neurons/reinforce", json!({"note_ids":[a,b]}))
        );
        let mut answer = json!({
            "neurons_boosted":2,"notes_wired":2,"synapses_reinforced":1,
            "energy_boost":0.2,"synapse_boost":0.05
        });
        let matches = |body: Value| {
            serde_json::from_value::<Reply>(body)
                .unwrap()
                .matches(&change)
        };
        assert!(matches(answer.clone()));
        answer["neurons_boosted"] = json!(1);
        assert!(!matches(answer.clone()));
        answer["neurons_boosted"] = json!(2);
        answer["synapse_boost"] = json!(0.1);
        assert!(!matches(answer));
    }
}
