//! How a request says a date.

use chrono::{DateTime, NaiveDate, NaiveTime, Utc};

/// A date that somebody says: a day (`2027-01-31`: when it begins, in UTC), or a moment (`2027-01-31T09:00:00+01:00`).
/// Nothing, or an empty text, is no date; what cannot be read is refused, and not taken for none. With
/// `#[serde(default, deserialize_with = "a_date")]`.
pub fn a_date<'de, D>(deserializer: D) -> Result<Option<DateTime<Utc>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let said: Option<String> = serde::Deserialize::deserialize(deserializer)?;
    let Some(said) = said.as_deref().map(str::trim).filter(|it| !it.is_empty()) else {
        return Ok(None);
    };
    if let Ok(day) = said.parse::<NaiveDate>() {
        return Ok(Some(day.and_time(NaiveTime::MIN).and_utc()));
    }
    let moment = DateTime::parse_from_rfc3339(said).map_err(|_| {
        serde::de::Error::custom(format!(
            "'{said}' is no date: say a day (2027-01-31) or a moment (2027-01-31T09:00:00Z)"
        ))
    })?;
    Ok(Some(moment.with_timezone(&Utc)))
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;

    #[derive(Debug, Deserialize)]
    struct Asked {
        #[serde(default, deserialize_with = "a_date")]
        by: Option<DateTime<Utc>>,
    }

    fn read(text: &str) -> Result<Option<String>, String> {
        let asked: Result<Asked, _> = serde_json::from_str(text);
        let asked = asked.map_err(|error| error.to_string())?;
        Ok(asked.by.map(|at| at.to_rfc3339()))
    }

    #[test]
    fn a_day_is_when_it_begins_and_a_moment_is_itself() {
        let is = |at: &str| Ok(Some(at.to_string()));
        assert_eq!(
            read(r#"{"by": "2027-01-31"}"#),
            is("2027-01-31T00:00:00+00:00")
        );
        assert_eq!(
            read(r#"{"by": "2027-01-31T01:00:00+01:00"}"#),
            is("2027-01-31T00:00:00+00:00")
        );
        for none in ["{}", r#"{"by": null}"#, r#"{"by": " "}"#] {
            assert_eq!(read(none), Ok(None), "{none}");
        }
    }

    #[test]
    fn what_is_no_date_is_refused() {
        for said in ["soon", "2027-02-30", "31/01/2027"] {
            let why = read(&format!(r#"{{"by": "{said}"}}"#)).unwrap_err();
            assert!(why.contains(&format!("'{said}' is no date")), "{why}");
        }
    }
}
