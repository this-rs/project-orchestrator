use std::collections::HashSet;

use icondata_lu as lu;
use leptos::prelude::*;
use uuid::Uuid;

use super::icon;
use crate::tr;

/// The things of a list that one has ticked. `Copy`, as every handle of a page.
#[derive(Clone, Copy)]
pub struct Selection {
    ticked: RwSignal<HashSet<Uuid>>,
    /// Where a range starts from.
    last: StoredValue<Option<Uuid>>,
}

impl Default for Selection {
    fn default() -> Self {
        Self {
            ticked: RwSignal::new(HashSet::new()),
            last: StoredValue::new(None),
        }
    }
}

impl Selection {
    pub fn has(&self, id: Uuid) -> bool {
        self.ticked.with(|ticked| ticked.contains(&id))
    }

    /// Those that are still in the list, in its order.
    pub fn among(&self, shown: &[Uuid]) -> Vec<Uuid> {
        let has = |id: &Uuid| self.has(*id);
        shown.iter().copied().filter(has).collect()
    }

    pub fn clear(&self) {
        self.ticked.set(HashSet::new());
        self.last.set_value(None);
    }

    /// Ticks everything, or nothing when everything was.
    pub fn all(&self, shown: &[Uuid]) {
        let every = self.among(shown).len() == shown.len();
        self.clear();
        if !every {
            self.ticked.set(shown.iter().copied().collect());
        }
    }

    /// One, or, with `range`, every one from the last to this one.
    pub fn toggle(&self, id: Uuid, range: bool, shown: &[Uuid]) {
        let at = |id: Uuid| shown.iter().position(|it| *it == id);
        let from = self.last.get_value().filter(|_| range).and_then(at);
        self.ticked.update(|ticked| match from.zip(at(id)) {
            Some((from, to)) => ticked.extend(&shown[from.min(to)..=from.max(to)]),
            None if !ticked.remove(&id) => {
                ticked.insert(id);
            }
            None => {}
        });
        self.last.set_value(Some(id));
    }
}

/// The box that ticks a row. Shift ticks up to it.
#[component]
pub fn Tick(
    id: Uuid,
    #[prop(into)] of: String,
    selection: Selection,
    shown: Callback<(), Vec<Uuid>>,
) -> impl IntoView {
    view! {
        <button type="button" role="checkbox" class="po-tick" aria-label=of
            aria-checked=move || selection.has(id).to_string()
            on:click=move |event| selection.toggle(id, event.shift_key(), &shown.run(()))>
            <span>{icon(lu::LuCheck)}</span>
        </button>
    }
}

/// What can be done with all those that are ticked.
#[component]
pub fn TickedBar(
    #[prop(into)] count: Signal<usize>,
    selection: Selection,
    on_delete: Callback<()>,
) -> impl IntoView {
    view! {
        <Show when=move || count.get() != 0>
            <div class="po-ticked" role="region" aria-live="polite">
                <span>{move || tr!("ui.bulk.selected", count = count.get())}</span>
                <button type="button" class="po-link" on:click=move |_| selection.clear()>{tr!("ui.bulk.deselect")}</button>
                <button type="button" class="vw-bouton vw-bouton--danger vw-bouton--petit" on:click=move |_| on_delete.run(())>
                    {tr!("ui.delete")}
                </button>
            </div>
        </Show>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_is_ticked_or_a_range_or_all() {
        let _owner = Owner::new();
        _owner.with(|| {
            let shown: Vec<Uuid> = (0..5).map(Uuid::from_u128).collect();
            let ticked = Selection::default();
            ticked.toggle(shown[3], false, &shown);
            ticked.toggle(shown[1], true, &shown);
            assert_eq!(ticked.among(&shown), shown[1..=3]);
            ticked.toggle(shown[2], false, &shown);
            assert_eq!(ticked.among(&shown), [shown[1], shown[3]]);
            // What left the list is not counted.
            assert_eq!(ticked.among(&shown[..2]), [shown[1]]);
            ticked.all(&shown);
            assert_eq!(ticked.among(&shown), shown);
            ticked.all(&shown);
            assert!(ticked.among(&shown).is_empty());
        });
    }
}
