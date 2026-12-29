//! What the router that learns from the conversations found, and what it follows.

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::feedback::Judged;
use po_contract::routing::{Metrics, Mode, Routing, RoutingConfig, RoutingFollows, SetRouting};

use super::operations::show;
use super::parts::sends;
use crate::api;
use crate::nav::Concept;
use crate::reading::{Reading, Shape, again_every, reading};
use crate::ui::{
    Choice, Empty, Facts, Field, Form, Gauge, Gauges, Notices, Page, RowsToCome, Section, Select,
    Switch, Switches, Tone, TryAgain, icon, percent, use_notices,
};
use crate::{tr, trn};

const CONFIG: &str = "/api/neural-routing/config";
/// Its numbers move with each message.
const EVERY_MS: u32 = 10_000;

#[component]
pub fn NeuralRouting() -> impl IntoView {
    let status = reading(|| async { api::get::<Routing>("/api/neural-routing/status").await });
    let config = reading(|| async {
        let said = api::get::<RoutingFollows>(CONFIG).await?;
        Ok(said.config)
    });
    let judged = reading(|| async { api::get::<Judged>("/api/feedback/stats").await });
    again_every(EVERY_MS, move || status.again());
    let turned = Turned {
        config,
        status,
        busy: RwSignal::new(false),
        notices: use_notices(),
    };
    // The switches stay where they are, and keep the focus, when one of them was turned.
    let shape = Memo::new(move |_| config.state.with(|it| Shape::of(it, |_| false)));
    let follows = move || match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=2 /> }.into_any(),
        Shape::Failed(why) => {
            let again = Callback::new(move |()| config.again());
            view! { <TryAgain title=tr!("intelLearning.neural.loadFailed") why=why again=again /> }
                .into_any()
        }
        _ => view! { <Follows of=turned /> }.into_any(),
    };
    view! {
        <Page title=Concept::NeuralRouting.name() says=tr!("front.routing.says")>
            <p class="po-hint">{tr!("front.routing.onlyLooks")}</p>
            {follows}
            {show(status, |it| view! { <Found it=it /> }.into_any())}
            {show(judged, |it| view! { <Said it=it /> }.into_any())}
        </Page>
    }
}

/// The router, as one changes it: what it follows, and what it does since.
#[derive(Clone, Copy)]
struct Turned {
    config: Reading<RoutingConfig>,
    status: Reading<Routing>,
    busy: RwSignal<bool>,
    notices: Notices,
}

impl Turned {
    fn is<T: PartialEq + Send + Sync + 'static>(
        self,
        what: impl Fn(RoutingConfig) -> T + Send + Sync + 'static,
    ) -> Memo<Option<T>> {
        Memo::new(move |_| self.config.ready().map(&what))
    }

    fn again(self) {
        self.status.again();
        self.config.again();
    }

    fn done(self) {
        self.notices.done(tr!("intelLearning.neural.configUpdated"));
        self.again();
    }

    fn change(self, with: SetRouting) {
        self.busy.set(true);
        leptos::task::spawn_local(async move {
            let done = api::change(Method::PUT, CONFIG, Some(&with)).await;
            if self.busy.try_set(false).is_some() {
                return;
            }
            match done {
                Ok(()) => self.done(),
                Err(why) => {
                    self.notices.failed(why.said());
                    self.again();
                }
            }
        });
    }
}

/// What is on, and what it looks for.
#[component]
fn Follows(of: Turned) -> impl IntoView {
    let edits = RwSignal::new(false);
    let is_on = of.is(|it| it.enabled);
    let collects = of.is(|it| it.collection.enabled);
    let on = |it: Memo<Option<bool>>| Signal::derive(move || it.get() == Some(true));
    // It is asked to collect, and does with the router only.
    let idle = Memo::new(move |_| of.status.ready().is_some_and(|it| !it.collecting));
    let has_model = Memo::new(move |_| of.status.ready().is_some_and(|it| it.policy_ready));
    let says = of.is(|it| {
        let days = trn!(
            "front.routing.days.one",
            "front.routing.days.other",
            it.nn.max_route_age_days as usize
        );
        [
            it.nn.top_k.to_string(),
            percent(f64::from(it.nn.min_similarity)),
            days,
            format!("{} ms", it.inference.timeout_ms),
        ]
    });
    let looks = move || {
        let names = [
            tr!("front.routing.neighbours"),
            tr!("intelLearning.neural.minSimilarity"),
            tr!("front.routing.oldest"),
            tr!("front.routing.atMost"),
        ];
        let items = names.into_iter().zip(says.get()?);
        let items = items.map(|(name, says)| (name, says.into_any())).collect();
        Some(view! { <Facts items=items /> })
    };
    let wants_model = of.is(|it| it.mode == Mode::Full);
    let model = move || {
        if has_model.get() {
            return view! { <Model of=of /> }.into_any();
        }
        let says = if wants_model.get() == Some(true) {
            tr!("front.routing.fullWithoutModel")
        } else {
            tr!("front.routing.noModel")
        };
        view! { <p class="po-hint">{says}</p> }.into_any()
    };
    let turn = move |on| {
        of.change(SetRouting {
            enabled: Some(on),
            ..Default::default()
        })
    };
    let collect = move |on| {
        of.change(SetRouting {
            collection_enabled: Some(on),
            ..Default::default()
        })
    };
    view! {
        <Section title=tr!("intelLearning.neural.activation")>
            <Switches>
                <Switch title=tr!("intelLearning.neural.toggleLabel") says=tr!("front.routing.onSays")
                    on=on(is_on) busy=of.busy turns=turn />
                <Switch title=tr!("intelLearning.neural.collection") says=tr!("intelLearning.neural.collectionDescription")
                    on=on(collects) busy=of.busy turns=collect />
            </Switches>
            <Show when=move || collects.get() == Some(true) && idle.get()>
                <p class="po-hint">{tr!("front.routing.notCollecting")}</p>
            </Show>
        </Section>
        <Section title=tr!("intelLearning.neural.parameters") says=tr!("front.routing.untilItStops")
            action=ViewFnOnce::from(move || view! {
                <button type="button" class="vw-bouton vw-bouton--petit" on:click=move |_| edits.set(true)>{tr!("projects.common.edit")}</button>
            })>
            {looks}
            {model}
        </Section>
        {move || {
            let it = edits.get().then(|| of.config.known())??;
            Some(view! { <Edit it=it open=edits of=of /> })
        }}
    }
}

/// What a trained model changes: a server without one does not show it.
#[component]
fn Model(of: Turned) -> impl IntoView {
    let choices = [
        (Mode::NN, tr!("intelLearning.neural.modeNn")),
        (Mode::Full, tr!("intelLearning.neural.modeFull")),
    ];
    let choices = choices.map(|(mode, name)| Choice::new(mode.to_string(), name));
    let is = of.is(|it| it.mode);
    let mode = RwSignal::new(String::new());
    Effect::new(move |_| mode.set(is.get().map(|it| it.to_string()).unwrap_or_default()));
    Effect::new(move |_| {
        let chosen = mode.get().parse::<Mode>().ok();
        if chosen.is_some() && chosen != is.get_untracked() {
            of.change(SetRouting {
                mode: chosen,
                ..Default::default()
            });
        }
    });
    let paused = Memo::new(move |_| of.status.ready().is_some_and(|it| it.cpu_guard_paused));
    view! {
        <Select label=tr!("intelLearning.neural.routingMode") choices=choices.to_vec() value=mode titled=true />
        <Show when=move || paused.get()>
            <p class=format!("po-status {}", Tone::Warning.class())>{icon(lu::LuCirclePause)}{tr!("intelLearning.neural.cpuPausedDetail")}</p>
        </Show>
    }
}

/// How many there are at least, in what one typed.
fn at_least_one<N: std::str::FromStr + PartialOrd + From<u8>>(typed: &str) -> Option<N> {
    typed.trim().parse().ok().filter(|n| *n >= N::from(1))
}

/// A share, typed as a percentage.
fn share(typed: &str) -> Option<f32> {
    let typed = typed.trim().trim_end_matches('%').trim().replace(',', ".");
    let share = typed.parse::<f32>().ok()? / 100.0;
    (0.0..=1.0).contains(&share).then_some(share)
}

#[component]
fn Edit(it: RoutingConfig, open: RwSignal<bool>, of: Turned) -> impl IntoView {
    let typed = |value: String| (RwSignal::new(value), RwSignal::new(None::<String>));
    let (neighbours, neighbours_wrong) = typed(it.nn.top_k.to_string());
    let near = (it.nn.min_similarity * 100.0).round().to_string();
    let (near, near_wrong) = typed(near);
    let (age, age_wrong) = typed(it.nn.max_route_age_days.to_string());
    let (at_most, at_most_wrong) = typed(it.inference.timeout_ms.to_string());
    let (busy, error) = (RwSignal::new(false), RwSignal::new(None));
    let save = move || {
        let with = SetRouting {
            nn_top_k: at_least_one(&neighbours.read_untracked()),
            nn_min_similarity: share(&near.read_untracked()),
            nn_max_route_age_days: at_least_one(&age.read_untracked()),
            inference_timeout_ms: at_least_one(&at_most.read_untracked()),
            ..Default::default()
        };
        let missing = [
            (with.nn_top_k.is_none(), neighbours_wrong),
            (with.nn_max_route_age_days.is_none(), age_wrong),
            (with.inference_timeout_ms.is_none(), at_most_wrong),
        ];
        for (is_missing, wrong) in missing {
            wrong.set(is_missing.then(|| tr!("front.routing.atLeastOne")));
        }
        near_wrong.set(
            with.nn_min_similarity
                .is_none()
                .then(|| tr!("front.routing.aShare")),
        );
        if missing.iter().any(|(is_missing, _)| *is_missing) || with.nn_min_similarity.is_none() {
            return;
        }
        sends(
            with,
            Method::PUT,
            CONFIG.into(),
            open,
            busy,
            error,
            move || of.done(),
        );
    };
    view! {
        <Form title=tr!("intelLearning.neural.parameters") save=tr!("intelLearning.neural.save") open=open busy=busy on_save=save>
            <Field label=tr!("front.routing.neighbours") kind="number" value=neighbours error=neighbours_wrong autofocus=true />
            <p class="po-hint">{tr!("front.routing.neighboursSays")}</p>
            <Field label=format!("{} (%)", tr!("intelLearning.neural.minSimilarity")) kind="number" value=near error=near_wrong />
            <p class="po-hint">{tr!("front.routing.nearSays")}</p>
            <Field label=tr!("intelLearning.neural.maxAge") kind="number" value=age error=age_wrong />
            <p class="po-hint">{tr!("intelLearning.neural.maxAgeDescription")}</p>
            <Field label=format!("{} (ms)", tr!("front.routing.atMost")) kind="number" value=at_most error=at_most_wrong />
            <p class="po-hint">{tr!("front.routing.atMostSays")}</p>
            {move || error.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </Form>
    }
}

/// What it found since the server started.
#[component]
fn Found(it: Routing) -> impl IntoView {
    let title = tr!("intelLearning.neural.performance");
    let Metrics {
        total_queries,
        hits,
        cache_hits,
        ..
    } = it.metrics;
    if total_queries == 0 {
        let says = if it.enabled {
            tr!("front.routing.nothingYet")
        } else {
            tr!("intelLearning.neural.noQueriesDescription")
        };
        return view! {
            <Section title=title><Empty title=tr!("intelLearning.neural.noQueries") says=says /></Section>
        }
        .into_any();
    }
    let share = |of: u64| (of as f64 / total_queries as f64).clamp(0.0, 1.0);
    let gauge = |name, says: String, level, means| Gauge {
        name,
        says: says.into_any(),
        level,
        means,
    };
    let missed = total_queries.saturating_sub(hits);
    // Those that were found only: none has a likeness when nothing was.
    let alike = (hits > 0).then(|| percent(it.metrics.avg_similarity));
    let worth = (hits > 0).then(|| {
        let worth = format!("{:.2}", it.metrics.avg_reward);
        format!("{} {worth}", tr!("intelLearning.neural.reward"))
    });
    let all = vec![
        gauge(
            tr!("intelLearning.neural.queries"),
            total_queries.to_string(),
            None,
            String::new(),
        ),
        gauge(
            tr!("intelLearning.neural.hitRate"),
            percent(share(hits)),
            Some((share(hits), Tone::Success)),
            tr!(
                "intelLearning.neural.hitRateDetail",
                hits = hits,
                misses = missed
            ),
        ),
        gauge(
            tr!("intelLearning.neural.cache"),
            percent(share(cache_hits)),
            None,
            tr!("intelLearning.neural.cacheDetail", count = cache_hits),
        ),
        gauge(
            tr!("intelLearning.neural.avgSimilarity"),
            alike.unwrap_or_else(|| "–".into()),
            None,
            worth.unwrap_or_default(),
        ),
    ];
    view! {
        <Section title=title says=tr!("front.routing.sinceItStarted")>
            <div class="po-numbers"><Gauges all=all /></div>
        </Section>
    }
    .into_any()
}

/// What people thought of the work: what it learns should agree with it.
#[component]
fn Said(it: Judged) -> impl IntoView {
    let n = it.total_feedback_count;
    let body = if n == 0 {
        view! {
            <Empty title=tr!("intelLearning.feedbackNone") says=tr!("intelLearning.feedbackNoneDescription") />
        }
        .into_any()
    } else {
        let items = vec![
            (tr!("intelLearning.feedbackCount"), n.to_string().into_any()),
            (
                tr!("intelLearning.feedbackAverage"),
                format!("{:.2}", it.avg_score).into_any(),
            ),
        ];
        view! { <Facts items=items /> }.into_any()
    };
    view! { <Section title=tr!("intelLearning.feedback") says=tr!("intelLearning.feedbackDescription")>{body}</Section> }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_typed_is_a_share_or_a_count() {
        assert_eq!(share("65"), Some(0.65));
        assert_eq!(share(" 65,5 % "), Some(0.655));
        assert_eq!(share("101"), None);
        assert_eq!(share(""), None);
        assert_eq!(at_least_one::<u32>("0"), None);
        assert_eq!(at_least_one::<u32>(" 12 "), Some(12));
        assert_eq!(at_least_one::<u32>("-1"), None);
    }
}
