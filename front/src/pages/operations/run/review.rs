//! The confirmation is for the projects and tasks on screen. The server
//! compares this same set with its prepared waves before creating the run.
use po_contract::{
    operations::Run,
    plans::{ExpectedPlan, ExpectedPlanTask, PlanProject, PlanStatus, PlanWhole},
    tasks::TaskExecutionProject,
    workspaces::{ProjectProfile, ProjectSeen},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use uuid::Uuid;

#[derive(Clone, Debug)]
pub(super) struct Review {
    pub id: Uuid,
    pub slug: String,
    pub root: String,
    pub scope: ExpectedPlan,
}

fn membership(members: &[PlanProject]) -> Option<BTreeMap<Uuid, &str>> {
    let ids: BTreeMap<_, _> = members.iter().map(|m| (m.id, m.slug.as_str())).collect();
    (ids.len() == members.len() && ids.values().collect::<BTreeSet<_>>().len() == ids.len())
        .then_some(ids)
}

pub(super) fn review(
    plan: &PlanWhole,
    projects: &[ProjectSeen],
    members: &[PlanProject],
    targets: &[(Uuid, TaskExecutionProject)],
) -> Option<Review> {
    let primary = plan.plan.project_id?;
    let ids = membership(members)?;
    let checkout = |id| {
        let slug = *ids.get(&id)?;
        let p = projects.iter().find(|p| p.id == id && p.slug == slug)?;
        let path = p.root_path.as_deref()?;
        (p.profile == ProjectProfile::Software && !path.trim().is_empty() && path != ".")
            .then_some((slug, path))
    };
    let (slug, root) = checkout(primary)?;
    if plan.plan.status != PlanStatus::Approved
        || plan.tasks.is_empty()
        || targets.len() != plan.tasks.len()
    {
        return None;
    }
    let mut tasks = Vec::new();
    let mut seen = BTreeSet::new();
    for (row, (task_id, target)) in plan.tasks.iter().zip(targets) {
        let project_id = target.effective_project_id?;
        checkout(project_id)?;
        if *task_id != row.task.id
            || !seen.insert(*task_id)
            || target.project_id.unwrap_or(primary) != project_id
            || membership(&target.projects)? != ids
        {
            return None;
        }
        tasks.push(ExpectedPlanTask {
            task_id: *task_id,
            project_id,
            status: row.task.status.clone(),
            depends_on: row.depends_on.clone(),
        });
    }
    let multi_project = ids.len() > 1;
    if multi_project && tasks.iter().all(|t| t.project_id == primary) {
        return None;
    }
    Some(Review {
        id: plan.plan.id,
        slug: slug.into(),
        root: root.into(),
        scope: ExpectedPlan {
            primary_project_id: primary,
            multi_project,
            tasks,
        },
    })
}

#[derive(Deserialize)]
pub(super) struct Started {
    pub run_id: Uuid,
    pub plan_id: Uuid,
    pub total_tasks: usize,
    pub total_waves: usize,
}

impl Review {
    pub fn request(&self, usd: &str, tokens: &str) -> Option<Value> {
        let usd = usd.trim().replace(',', ".");
        let amount = usd.parse::<f64>().ok()?;
        let cap = tokens.trim().parse::<u64>().ok()?;
        // Never round a user-entered limit in the JavaScript bridge.
        if !amount.is_finite() || amount <= 0.0 || !(1..=9_007_199_254_740_991).contains(&cap) {
            return None;
        }
        Some(json!({
            "cwd": self.root, "project_slug": self.slug, "triggered_by": "manual",
            "expected_plan": self.scope, "max_cost_usd": amount, "max_tokens": cap,
        }))
    }

    pub fn accepted(&self, started: &Started) -> bool {
        !started.run_id.is_nil()
            && started.plan_id == self.id
            && started.total_waves > 0
            && started.total_tasks == self.scope.tasks.len()
    }
}

pub(super) fn recorded(started: &Started, request: &Value, run: &Run) -> bool {
    run.run_id == started.run_id
        && run.plan_id == started.plan_id
        && run.total_tasks == started.total_tasks
        && run.limits.as_ref().is_some_and(|limits| {
            request["max_cost_usd"].as_f64() == Some(limits.budget.max_cost_usd)
                && limits.session_max_tokens.is_some()
                && request["max_tokens"].as_u64() == limits.session_max_tokens
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::from_value;

    fn id(n: u128) -> Uuid {
        Uuid::from_u128(n)
    }

    fn fixture() -> (
        PlanWhole,
        Vec<ProjectSeen>,
        Vec<PlanProject>,
        Vec<(Uuid, TaskExecutionProject)>,
    ) {
        let when = "2026-01-01T00:00:00Z";
        let plan = from_value(json!({
            "plan":{"id":id(11),"title":"p","status":"approved","created_at":when,
                "created_by":"fixture","description":"","priority":1,"project_id":id(1)},
            "tasks":[{"task":{"id":id(12),"description":"done","status":"completed","created_at":when},
                "steps":[],"decisions":[],"depends_on":[]}],"constraints":[]
        })).unwrap();
        let projects = (1..=2)
            .map(|n| {
                from_value(json!({
                    "id":id(n),"name":"fixture","slug":format!("repo-{n}"),"created_at":when,
                    "root_path":format!("/tmp/project-{n}")
                }))
                .unwrap()
            })
            .collect();
        let members = vec![PlanProject {
            id: id(1),
            slug: "repo-1".into(),
            name: "one".into(),
        }];
        let target = TaskExecutionProject {
            project_id: None,
            effective_project_id: Some(id(1)),
            projects: members.clone(),
        };
        (plan, projects, members, vec![(id(12), target)])
    }

    #[test]
    fn exact_request_and_history_require_both_limits() {
        let (p, projects, members, targets) = fixture();
        let r = review(&p, &projects, &members, &targets).unwrap();
        let req = r.request("2,50", "44").unwrap();
        assert_eq!(
            req,
            json!({"cwd":"/tmp/project-1","project_slug":"repo-1","triggered_by":"manual",
            "expected_plan":{"primary_project_id":id(1),"multi_project":false,"tasks":[
                {"task_id":id(12),"project_id":id(1),"status":"completed","depends_on":[]}]},
            "max_cost_usd":2.5,"max_tokens":44})
        );
        let mut start = Started {
            run_id: id(15),
            plan_id: p.plan.id,
            total_tasks: 1,
            total_waves: 1,
        };
        assert!(r.accepted(&start));
        let mut wire = json!({"run_id":id(15),"plan_id":p.plan.id,"total_tasks":1,
            "completed_tasks":[id(12)],"failed_tasks":[],"status":"completed",
            "started_at":"2026-01-01T00:00:00Z"});
        let matches = |s: &Started, w| recorded(s, &req, &from_value(w).unwrap());
        assert!(!matches(&start, wire.clone()));
        wire["limits"] = json!({"budget":{"max_cost_usd":2.5,"max_tokens":44}});
        assert!(!matches(&start, wire.clone()));
        wire["limits"]["session_max_tokens"] = json!(44);
        assert!(matches(&start, wire.clone()));
        wire["limits"]["budget"]["max_cost_usd"] = json!(2.51);
        assert!(!matches(&start, wire.clone()));
        wire["limits"]["budget"]["max_cost_usd"] = json!(2.5);
        start.run_id = id(16);
        assert!(!matches(&start, wire));
        start.plan_id = id(17);
        assert!(!r.accepted(&start));
    }

    #[test]
    fn rejects_missing_zero_and_rounded_limits() {
        let (p, projects, members, targets) = fixture();
        let r = review(&p, &projects, &members, &targets).unwrap();
        for bad in ["", "0", "NaN", "inf", "-0.1", "1,5.5", "1e999"] {
            assert!(r.request(bad, "1").is_none());
        }
        for bad in [
            "",
            "0",
            "1.5",
            "-1",
            "9007199254740992",
            "18446744073709551616",
        ] {
            assert!(r.request("2", bad).is_none());
        }
    }

    #[test]
    fn stale_foreign_or_unapproved_projects_cannot_be_confirmed() {
        let (mut p, projects, members, mut targets) = fixture();
        assert!(review(&p, &projects[1..], &members, &targets).is_none());
        targets[0].1.project_id = Some(id(2));
        assert!(review(&p, &projects, &members, &targets).is_none());
        targets[0].1.project_id = None;
        p.plan.status = PlanStatus::Draft;
        assert!(review(&p, &projects, &members, &targets).is_none());
        p.plan.status = PlanStatus::Approved;
        targets[0].0 = id(14);
        assert!(review(&p, &projects, &members, &targets).is_none());
    }

    #[test]
    fn multi_project_requires_explicit_consistent_targets_and_unique_tasks() {
        let (mut p, projects, mut members, mut targets) = fixture();
        members.push(PlanProject {
            id: id(2),
            slug: "repo-2".into(),
            name: "two".into(),
        });
        assert!(review(&p, &projects, &members, &targets).is_none());
        targets[0].1.projects = members.clone();
        assert!(review(&p, &projects, &members, &targets).is_none());
        targets[0].1.project_id = Some(id(2));
        targets[0].1.effective_project_id = Some(id(2));
        let r = review(&p, &projects, &members, &targets).unwrap();
        assert!(r.scope.multi_project);
        assert_eq!(r.scope.tasks[0].project_id, id(2));
        p.tasks.push(p.tasks[0].clone());
        targets.push(targets[0].clone());
        assert!(review(&p, &projects, &members, &targets).is_none());
        p.tasks[1].task.id = id(18);
        p.tasks[1].depends_on = vec![id(12)];
        targets[1].0 = id(18);
        let r = review(&p, &projects, &members, &targets).unwrap();
        assert_eq!(r.scope.tasks[1].depends_on, vec![id(12)]);
    }
}
