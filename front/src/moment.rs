//! Dates, as a list says them: how long ago, then which day. What time it is, and where, is asked to the browser.

use crate::texts;
use crate::tr;

/// 1 to 12.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Month(pub u32);

/// A moment, where whoever looks is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Moment {
    /// Since 1970.
    pub ms: f64,
    pub year: i32,
    pub month: Month,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
}

/// A date of the wire, in milliseconds since 1970.
pub fn instant(said: &str) -> Option<i64> {
    let at = chrono::DateTime::parse_from_rfc3339(said).ok()?;
    Some(at.timestamp_millis())
}

/// Now, in milliseconds since 1970.
pub fn now_ms() -> i64 {
    js_sys::Date::now() as i64
}

impl Moment {
    fn of(date: &js_sys::Date) -> Self {
        Self {
            ms: date.get_time(),
            year: date.get_full_year() as i32,
            month: Month(date.get_month() + 1),
            day: date.get_date(),
            hour: date.get_hours(),
            minute: date.get_minutes(),
        }
    }

    pub fn now() -> Self {
        Self::of(&js_sys::Date::new_0())
    }

    pub fn at(ms: i64) -> Self {
        Self::of(&js_sys::Date::new(&(ms as f64).into()))
    }

    /// The day it is, counted from the same day for all: two moments of the same day here have the same.
    fn day_number(&self) -> i64 {
        // Howard Hinnant's `days_from_civil`: https://howardhinnant.github.io/date_algorithms.html
        let (month, day) = (i64::from(self.month.0), i64::from(self.day));
        let year = i64::from(self.year) - i64::from(month <= 2);
        let era = year.div_euclid(400);
        let of_era = year - era * 400;
        let of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
        era * 146_097 + of_era * 365 + of_era / 4 - of_era / 100 + of_year
    }
}

fn day(at: &Moment, with_year: bool) -> String {
    if with_year {
        return the_day(at.year, at.month.0, at.day);
    }
    let month = texts::month(at.month);
    tr!("ui.time.dayMonth", day = at.day, month = month)
}

/// A day that somebody gave: it is the same wherever one looks from.
pub fn the_day(year: i32, month: u32, day: u32) -> String {
    let month = texts::month(Month(month));
    tr!(
        "ui.time.dayMonthYear",
        day = day,
        month = month,
        year = year
    )
}

/// `now`, `5m`, `3h`, `2d`, then the day, with its year when it is not this one.
pub fn ago(at: &Moment, now: &Moment) -> String {
    let (since, to_come) = ((now.ms - at.ms).abs(), at.ms > now.ms);
    let minutes = (since / 60_000.0) as i64;
    let (hours, days) = (minutes / 60, minutes / 1440);
    match (to_come, minutes) {
        (_, 0) => tr!("ui.time.now"),
        (false, 1..60) => tr!("ui.time.minutes", n = minutes),
        (true, 1..60) => tr!("ui.time.inMinutes", n = minutes),
        (false, 60..1440) => tr!("ui.time.hours", n = hours),
        (true, 60..1440) => tr!("ui.time.inHours", n = hours),
        (false, 1440..10080) => tr!("ui.time.days", n = days),
        (true, 1440..10080) => tr!("ui.time.inDays", n = days),
        _ => day(at, at.year != now.year),
    }
}

/// The day and the time: what a date says when one stops on it.
pub fn in_full(at: &Moment) -> String {
    let time = format!("{:02}:{:02}", at.hour, at.minute);
    tr!("ui.time.dateTime", date = day(at, true), time = time)
}

/// How a list that goes back in time is cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Recency {
    Today,
    Yesterday,
    ThisWeek,
    ThisMonth,
    Older,
}

impl Recency {
    pub fn of(at: &Moment, now: &Moment) -> Self {
        match now.day_number() - at.day_number() {
            ..=0 => Self::Today,
            1 => Self::Yesterday,
            2..=7 => Self::ThisWeek,
            8..=30 => Self::ThisMonth,
            _ => Self::Older,
        }
    }

    pub fn title(self) -> String {
        match self {
            Self::Today => tr!("ui.recency.today"),
            Self::Yesterday => tr!("ui.recency.yesterday"),
            Self::ThisWeek => tr!("ui.recency.previous7"),
            Self::ThisMonth => tr!("ui.recency.previous30"),
            Self::Older => tr!("ui.recency.older"),
        }
    }
}

/// The groups that have something, in order; inside one, the order that they came in.
pub fn by_recency<T>(items: Vec<T>, when: impl Fn(&T) -> Recency) -> Vec<(Recency, Vec<T>)> {
    let mut groups: Vec<(Recency, Vec<T>)> = Vec::new();
    for item in items {
        let recency = when(&item);
        match groups.iter_mut().find(|(known, _)| *known == recency) {
            Some((_, group)) => group.push(item),
            None => groups.push((recency, vec![item])),
        }
    }
    groups.sort_by_key(|(recency, _)| *recency);
    groups
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moment(year: i32, month: u32, day: u32, hour: u32) -> Moment {
        let mut at = Moment {
            ms: 0.0,
            year,
            month: Month(month),
            day,
            hour,
            minute: 5,
        };
        at.ms = at.day_number() as f64 * 86_400_000.0 + f64::from(hour) * 3_600_000.0;
        at
    }

    #[test]
    fn a_date_is_said_by_how_long_ago_then_by_its_day() {
        let now = moment(2026, 12, 26, 9);
        let ago = |at: Moment| ago(&at, &now);
        assert_eq!(ago(now), "now");
        assert_eq!(ago(moment(2026, 12, 26, 6)), "3h");
        assert_eq!(ago(moment(2026, 12, 24, 9)), "2d");
        assert_eq!(ago(moment(2026, 12, 26, 12)), "in 3h");
        assert_eq!(ago(moment(2026, 9, 12, 9)), "12 Sep");
        assert_eq!(ago(moment(2025, 9, 12, 9)), "12 Sep 2025");
        assert_eq!(in_full(&moment(2025, 9, 12, 9)), "12 Sep 2025, 09:05");
    }

    /// The day changes at midnight here, not after twenty-four hours.
    #[test]
    fn yesterday_is_the_day_before_whatever_the_time() {
        let now = moment(2026, 1, 1, 0);
        assert_eq!(
            Recency::of(&moment(2025, 12, 31, 23), &now),
            Recency::Yesterday
        );
        assert_eq!(
            Recency::of(&moment(2025, 12, 25, 1), &now),
            Recency::ThisWeek
        );
        assert_eq!(
            Recency::of(&moment(2025, 12, 24, 1), &now),
            Recency::ThisMonth
        );
        assert_eq!(Recency::of(&moment(2025, 12, 1, 1), &now), Recency::Older);
        assert_eq!(Recency::of(&moment(2026, 1, 1, 8), &now), Recency::Today);
    }

    #[test]
    fn the_groups_are_in_order_and_keep_the_order_inside() {
        use Recency::*;
        let items = vec![(1, Older), (2, Today), (3, Older), (4, Yesterday)];
        let groups = by_recency(items, |(_, recency)| *recency);
        let ids = |at: usize| groups[at].1.iter().map(|(id, _)| *id).collect::<Vec<_>>();
        assert_eq!(groups.len(), 3);
        assert_eq!((ids(0), ids(1), ids(2)), (vec![2], vec![4], vec![1, 3]));
    }
}
