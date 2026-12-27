//! What was said is read a page at a time, from wherever one asks, and what was too long is read apart.

use chrono::{DateTime, Duration, Utc};

use super::*;

const FIRST: &str = "2026-12-27T08:00:00Z";

/// So many events, a minute apart, then an answer that was too long: its text, and what a model was given of it.
async fn long(h: &ActionHarness, many: i64, full_text: &str) -> (Uuid, Uuid) {
    let (id, key) = (seed_session(h).await, Uuid::new_v4());
    let from: DateTime<Utc> = FIRST.parse().unwrap();
    let event = |seq: i64, event_type: &str, data: Value| ChatEventRecord {
        id: Uuid::new_v4(),
        session_id: id,
        seq,
        event_type: event_type.into(),
        data: data.to_string(),
        created_at: from + Duration::minutes(seq - 1),
    };
    let said = |seq: i64| {
        let data = json!({"type": "user_message", "content": seq.to_string()});
        event(seq, "user_message", data)
    };
    let mut events: Vec<ChatEventRecord> = (1..=many).map(said).collect();
    let spilled = json!({"key": key, "tool_result_id": "t", "full_text": full_text});
    let given = json!({"type": "tool_result", "id": "t", "result": "…", "is_error": false});
    events.push(event(many + 1, "tool_result_spill", spilled));
    events.push(event(many + 2, "tool_result", given));
    h.graph.store_chat_events(id, events).await.unwrap();
    (id, key)
}

#[tokio::test]
async fn a_page_is_the_one_around_a_time() {
    let h = action_harness(None).await;
    let (id, _) = long(&h, 98, "all of it").await;
    let first: DateTime<Utc> = FIRST.parse().unwrap();
    // The minute, where the page begins, and the first that it has.
    for (minute, offset) in [(50, 45), (0, 0), (-5, 0), (3, 0), (97, 90), (5_000, 90)] {
        let at = (first + Duration::minutes(minute)).timestamp();
        let uri = format!("{}?around={at}&limit=10", msg_uri(id));
        let (status, page) = call(&h.app, auth_get(&uri)).await;
        assert_eq!(status, StatusCode::OK, "{page}");
        assert_eq!(
            (&page["offset"], &page["total_count"]),
            (&json!(offset), &json!(100))
        );
        assert_eq!(page["messages"][0]["seq"], json!(offset + 1), "{minute}");
        assert_eq!(page["messages"].as_array().unwrap().len(), 10);
    }
}

#[tokio::test]
async fn an_answer_that_was_too_long_is_read_apart() {
    let h = action_harness(None).await;
    // Of two bytes each, after one of one: no part ends in the middle of a letter.
    let whole = format!("a{}", "é".repeat(200_000));
    let (id, key) = long(&h, 3, &whole).await;
    let (_, page) = call(&h.app, auth_get(&msg_uri(id))).await;
    let told = &page["messages"][3];
    assert_eq!(
        (&told["type"], &told["key"], &told["bytes"]),
        (&json!("tool_result_spill"), &json!(key), &json!(400_001))
    );
    assert!(
        told.get("full_text").is_none(),
        "a page does not weigh what it only names"
    );

    let one = msg_uri(id).replace("/messages", &format!("/spilled/{key}"));
    let (mut read, mut from) = (String::new(), Some(0));
    while let Some(at) = from {
        let uri = format!("{one}?seq=5&from={at}");
        let (status, part) = call(&h.app, auth_get(&uri)).await;
        assert_eq!(status, StatusCode::OK, "{part}");
        // As the screens read it.
        let part: po_contract::conversations::Spilled = serde_json::from_value(part).unwrap();
        assert_eq!(part.bytes, 400_001);
        read += &part.text;
        from = part.next;
    }
    assert!(read == whole, "{} of {}", read.len(), whole.len());
    // Nobody has to know where it is.
    let (status, part) = call(&h.app, auth_get(&one)).await;
    assert_eq!((status, &part["next"]), (StatusCode::OK, &json!(262_143)));

    let (status, _) = call(&h.app, auth_get(&format!("{one}?from=2"))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let another = one.replace(&key.to_string(), &Uuid::new_v4().to_string());
    let (status, _) = call(&h.app, auth_get(&another)).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}
