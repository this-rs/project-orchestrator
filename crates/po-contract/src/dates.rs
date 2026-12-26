//! How a request says a date.

use chrono::{DateTime, NaiveDate, NaiveTime, Utc};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A date that somebody says: a day (`2027-01-31`: when it begins, in UTC), or a moment (`2027-01-31T09:00:00+01:00`).
/// Nothing, or an empty text, is no date; what cannot be read is refused, and not taken for none. With
/// `#[serde(default, deserialize_with = "a_date")]`.
pub fn a_date<'de, D>(deserializer: D) -> Result<Option<DateTime<Utc>>, D::Error>
where
    D: Deserializer<'de>,
{
    let said = Option::<String>::deserialize(deserializer)?;
    read(said.as_deref()).map_err(serde::de::Error::custom)
}

fn read(said: Option<&str>) -> Result<Option<DateTime<Utc>>, String> {
    let Some(said) = said.map(str::trim).filter(|it| !it.is_empty()) else {
        return Ok(None);
    };
    if let Ok(day) = said.parse::<NaiveDate>() {
        return Ok(Some(day.and_time(NaiveTime::MIN).and_utc()));
    }
    let moment = DateTime::parse_from_rfc3339(said).map_err(|_| {
        format!("'{said}' is no date: say a day (2027-01-31) or a moment (2027-01-31T09:00:00Z)")
    })?;
    Ok(Some(moment.with_timezone(&Utc)))
}

/// What a request does to a date that is kept: nothing when it does not speak of it (or says `null`), another one, or none
/// any more, that an empty text says. With `#[serde(default, skip_serializing_if = "DateChange::is_left")]`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DateChange {
    #[default]
    Left,
    Taken,
    To(DateTime<Utc>),
}

impl DateChange {
    pub fn is_left(&self) -> bool {
        *self == Self::Left
    }

    /// The new one, when there is another.
    pub fn new_date(self) -> Option<DateTime<Utc>> {
        match self {
            Self::To(date) => Some(date),
            Self::Left | Self::Taken => None,
        }
    }

    pub fn apply(self, to: &mut Option<DateTime<Utc>>) {
        if !self.is_left() {
            *to = self.new_date();
        }
    }
}

impl<'de> Deserialize<'de> for DateChange {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let said = Option::<String>::deserialize(deserializer)?;
        let date = read(said.as_deref()).map_err(serde::de::Error::custom)?;
        Ok(match (said, date) {
            (None, _) => Self::Left,
            (Some(_), None) => Self::Taken,
            (Some(_), Some(date)) => Self::To(date),
        })
    }
}

impl Serialize for DateChange {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Left => serializer.serialize_none(),
            Self::Taken => serializer.serialize_str(""),
            Self::To(date) => date.serialize(serializer),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Deserialize)]
    struct Asked {
        #[serde(default, deserialize_with = "a_date")]
        by: Option<DateTime<Utc>>,
    }

    fn asked(text: &str) -> Result<Option<String>, String> {
        let asked: Result<Asked, _> = serde_json::from_str(text);
        let asked = asked.map_err(|error| error.to_string())?;
        Ok(asked.by.map(|at| at.to_rfc3339()))
    }

    #[test]
    fn a_day_is_when_it_begins_and_a_moment_is_itself() {
        let is = |at: &str| Ok(Some(at.to_string()));
        assert_eq!(
            asked(r#"{"by": "2027-01-31"}"#),
            is("2027-01-31T00:00:00+00:00")
        );
        assert_eq!(
            asked(r#"{"by": "2027-01-31T01:00:00+01:00"}"#),
            is("2027-01-31T00:00:00+00:00")
        );
        for none in ["{}", r#"{"by": null}"#, r#"{"by": " "}"#] {
            assert_eq!(asked(none), Ok(None), "{none}");
        }
    }

    #[test]
    fn what_is_no_date_is_refused() {
        for said in ["soon", "2027-02-30", "31/01/2027"] {
            let why = asked(&format!(r#"{{"by": "{said}"}}"#)).unwrap_err();
            assert!(why.contains(&format!("'{said}' is no date")), "{why}");
        }
    }

    #[test]
    fn a_date_is_left_or_taken_away_or_another() {
        #[derive(Default, Serialize, Deserialize)]
        struct Changed {
            #[serde(default, skip_serializing_if = "DateChange::is_left")]
            by: DateChange,
        }
        let to = DateChange::To("2027-01-31T00:00:00Z".parse().unwrap());
        for (said, by) in [
            ("{}", DateChange::Left),
            (r#"{"by": null}"#, DateChange::Left),
            (r#"{"by": ""}"#, DateChange::Taken),
            (r#"{"by": "2027-01-31"}"#, to),
        ] {
            let read: Changed = serde_json::from_str(said).unwrap();
            assert_eq!(read.by, by, "{said}");
            let again = serde_json::to_string(&read).unwrap();
            let again: Changed = serde_json::from_str(&again).unwrap();
            assert_eq!(again.by, by, "{said}");
        }
        assert_eq!(serde_json::to_string(&Changed::default()).unwrap(), "{}");
        assert!(serde_json::from_str::<Changed>(r#"{"by": "soon"}"#).is_err());

        let mut kept = to.new_date();
        DateChange::Left.apply(&mut kept);
        assert_eq!(kept, to.new_date());
        DateChange::Taken.apply(&mut kept);
        assert_eq!(kept, None);
    }
}
