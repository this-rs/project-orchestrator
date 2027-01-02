//! What is kept of the trajectories of the neural routing, on every store that keeps them. Neo4j has other
//! trajectories in its base: a check looks for its own.
use std::time::Duration;

use chrono::{DateTime, TimeZone, Utc};
use neural_routing_runtime::{Trajectory, TrajectoryFilter, TrajectoryNode, TrajectoryStore};
use serde_json::json;
use uuid::Uuid;

pub fn at(seconds: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(1_700_000_000 + seconds, 0).unwrap()
}

/// The directions of a plane that this run has for itself, among the 256 dimensions.
pub struct Plane([usize; 2]);

impl Plane {
    pub fn new() -> Self {
        let [one, two, ..] = *Uuid::new_v4().as_bytes();
        let two = if one == two { !two } else { two };
        Self([one, two].map(usize::from))
    }

    pub fn at(&self, degrees: f32) -> Vec<f32> {
        let mut direction = vec![0.0; 256];
        let (sine, cosine) = degrees.to_radians().sin_cos();
        direction[self.0[0]] = cosine;
        direction[self.0[1]] = sine;
        direction
    }
}

/// A trajectory of so many decisions, given the last first.
pub fn a_trajectory(session: &str, question: Vec<f32>, reward: f64, steps: usize) -> Trajectory {
    let decision = |order| TrajectoryNode {
        id: Uuid::new_v4(),
        context_embedding: question.clone(),
        action_type: format!("code.action_{order}"),
        action_params: json!({"query": "where", "step": order}),
        alternatives_count: 4,
        chosen_index: 1,
        confidence: 0.75,
        local_reward: 0.25,
        cumulative_reward: 0.25 * (order + 1) as f64,
        delta_ms: 120,
        order,
    };
    let nodes = (0..steps).rev().map(decision).collect();
    Trajectory {
        id: Uuid::new_v4(),
        session_id: session.to_string(),
        query_embedding: question,
        total_reward: reward,
        step_count: steps,
        duration_ms: 120 * steps as u64,
        nodes,
        created_at: at(0),
        protocol_run_id: None,
    }
}

fn told(t: &Trajectory) -> serde_json::Value {
    serde_json::to_value(t).unwrap()
}

/// A trajectory is given back whole, with its decisions in their order; once deleted, it is not there.
pub async fn check_a_trajectory_is_kept_whole(store: &dyn TrajectoryStore) {
    let question = Plane::new().at(0.0);
    let mut first = a_trajectory("whole", question.clone(), 0.5, 3);
    first.protocol_run_id = Some(Uuid::new_v4());
    store.store_trajectory(&first).await.unwrap();
    first.nodes.reverse();
    let read = store.get_trajectory(&first.id).await.unwrap().unwrap();
    assert_eq!(told(&read), told(&first));

    let others = [2, 0].map(|steps| a_trajectory("whole", question.clone(), 0.1, steps));
    assert_eq!(store.store_trajectories_batch(&others).await.unwrap(), 2);
    assert_eq!(store.store_trajectories_batch(&[]).await.unwrap(), 0);
    for mut other in others.clone() {
        other.nodes.reverse();
        let read = store.get_trajectory(&other.id).await.unwrap().unwrap();
        assert_eq!(told(&read), told(&other));
    }

    for t in [&first, &others[0], &others[1]] {
        assert!(store.delete_trajectory(&t.id).await.unwrap());
        assert!(store.get_trajectory(&t.id).await.unwrap().is_none());
        assert!(!store.delete_trajectory(&t.id).await.unwrap());
    }
}

/// A list has the newest first, without their decisions. A bound of a filter is in.
pub async fn check_the_trajectories_are_listed(store: &dyn TrajectoryStore) {
    let session = format!("listed-{}", Uuid::new_v4());
    let question = Plane::new().at(0.0);
    let mut all: Vec<Trajectory> = [(0.1, 1), (0.5, 2), (0.9, 3), (0.9, 5)]
        .map(|(reward, steps)| a_trajectory(&session, question.clone(), reward, steps))
        .into();
    // The two last ones are of one instant: then the greatest identifier is first.
    for (t, age) in all.iter_mut().zip([30, 20, 10, 10]) {
        t.created_at = at(-age);
    }
    if all[2].id > all[3].id {
        all.swap(2, 3);
    }
    store.store_trajectories_batch(&all).await.unwrap();
    let list = |filter: TrajectoryFilter| {
        let filter = TrajectoryFilter {
            session_id: Some(session.clone()),
            ..filter
        };
        async move {
            let list = store.list_trajectories(&filter).await.unwrap();
            assert!(list.iter().all(|t| t.nodes.is_empty()));
            list.into_iter().map(|t| t.id).collect::<Vec<_>>()
        }
    };
    let ids = |of: &[usize]| of.iter().map(|n| all[*n].id).collect::<Vec<_>>();
    assert_eq!(list(TrajectoryFilter::default()).await, ids(&[3, 2, 1, 0]));
    let page = TrajectoryFilter {
        offset: Some(1),
        limit: Some(2),
        ..Default::default()
    };
    assert_eq!(list(page).await, ids(&[2, 1]));
    let worth = TrajectoryFilter {
        min_reward: Some(0.5),
        max_reward: Some(0.8),
        ..Default::default()
    };
    assert_eq!(list(worth).await, ids(&[1]));
    let long = TrajectoryFilter {
        min_steps: Some(1),
        max_steps: Some(2),
        ..Default::default()
    };
    assert_eq!(list(long).await, ids(&[1, 0]));
    let recent = TrajectoryFilter {
        from_date: Some(at(-20)),
        to_date: Some(at(-10)),
        ..Default::default()
    };
    assert_eq!(list(recent).await, ids(&[3, 2, 1]));
    for t in &all {
        store.delete_trajectory(&t.id).await.unwrap();
    }
}

/// The nearest questions are first, and none is farther than asked.
pub async fn check_the_nearest_trajectories_are_found(store: &dyn TrajectoryStore) {
    let plane = Plane::new();
    let around = [120.0, 20.0, 0.0, 60.0];
    let all = around.map(|degrees| a_trajectory("near", plane.at(degrees), 0.5, 1));
    store.store_trajectories_batch(&all).await.unwrap();
    let mut found = Vec::new();
    // An index of Neo4j takes what was written a moment later.
    for _ in 0..50 {
        found = store.search_similar(&plane.at(0.0), 10, 0.7).await.unwrap();
        found.retain(|(t, _)| all.iter().any(|one| one.id == t.id));
        if found.len() == 3 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    let ids: Vec<Uuid> = found.iter().map(|(t, _)| t.id).collect();
    assert_eq!(ids, [all[2].id, all[1].id, all[3].id]);
    // The index of Neo4j rounds the vectors.
    for ((_, score), wanted) in found.iter().zip([1.0, 0.9698, 0.75]) {
        assert!((score - wanted).abs() < 0.05, "{score} is not {wanted}");
    }
    let nearest = store.search_similar(&plane.at(0.0), 1, 0.7).await.unwrap();
    assert_eq!(nearest.len(), 1);
    assert_eq!(nearest[0].0.id, all[2].id);
    for t in &all {
        store.delete_trajectory(&t.id).await.unwrap();
    }
}

/// The trajectories are counted, and what they were worth is told.
pub async fn check_the_trajectories_are_counted(store: &dyn TrajectoryStore) {
    let question = Plane::new().at(0.0);
    let all = [0.0, 0.5, 1.0].map(|reward| a_trajectory("counted", question.clone(), reward, 1));
    store.store_trajectories_batch(&all).await.unwrap();
    assert!(store.count().await.unwrap() >= 3);
    let stats = store.get_stats().await.unwrap();
    assert!(stats.total_count >= 3 && stats.avg_step_count > 0.0);
    let worth = &stats.reward_distribution;
    let order = [
        worth.min, worth.p25, worth.p50, worth.p75, worth.p90, worth.max,
    ];
    assert!(order.is_sorted(), "{order:?}");
    assert!(worth.min <= 0.0 && worth.max >= 1.0);
    for t in &all {
        store.delete_trajectory(&t.id).await.unwrap();
    }
}
