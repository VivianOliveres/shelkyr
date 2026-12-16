//! The grouping layer: it turns a method's decisions into detections, one per episode
//! (`.claude/decisions/evaluation.md`, 2026-11-30: the detector groups, the scorer merges
//! nothing, and a duplicate is counted).
//!
//! A method decides, message after message, that an incident is under way; this layer says
//! which of those decisions opens a new episode, and so becomes a `detection` row. An episode
//! stays open while decisions keep coming less than the quiet period apart: a condition that
//! stays breached decides again at each new point, which keeps its episode open. Once the
//! replay clock has run a whole quiet period past the last decision, the next decision opens
//! a new episode.
//!
//! The quiet period counts from the last decision rather than from a "cleared" event: a
//! series that goes silent while breached (no row, no traffic) never sends one, and silence
//! must neither hold an episode open forever nor close it at once. Time is the replay clock
//! of each decision, passed in: nothing here reads the wall clock, and the clock between two
//! decisions does not matter, so the replay speed cannot change a result.
//!
//! An `Episodes` is the episodes of one key. The key is the method's: `robust_z` keeps one
//! per component, or per component and family, as its experiment's `episode_key` says
//! (`robust_z.rs`); `static_threshold` keeps one for the whole system.

/// The episodes of one run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Episodes {
    quiet_ms: i64,
    /// The replay clock of the latest decision, None before the first.
    last_decision_ms: Option<i64>,
}

impl Episodes {
    pub fn new(quiet_ms: i64) -> Self {
        Self {
            quiet_ms,
            last_decision_ms: None,
        }
    }

    /// A decision of the method at `clock_ms`: true when it opens a new episode, which is
    /// then written as a detection; false when it falls in the open one, which it extends.
    pub fn decide(&mut self, clock_ms: i64) -> bool {
        let opens = self
            .last_decision_ms
            .is_none_or(|last| clock_ms.saturating_sub(last) >= self.quiet_ms);
        self.last_decision_ms = Some(clock_ms);
        opens
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINUTE: i64 = 60_000;
    /// 2021-03-04T02:00:00Z.
    const T: i64 = 1_614_823_200_000;

    /// The clocks among `decisions` that open an episode, with a quiet period of 15 minutes.
    fn opening(decisions: &[i64]) -> Vec<i64> {
        let mut episodes = Episodes::new(15 * MINUTE);
        decisions
            .iter()
            .copied()
            .filter(|clock| episodes.decide(*clock))
            .collect()
    }

    #[test]
    fn first_decision_opens_an_episode() {
        assert_eq!(opening(&[T]), [T]);
    }

    #[test]
    fn decisions_closer_than_the_quiet_period_stay_in_one_episode() {
        assert_eq!(opening(&[T, T, T + MINUTE, T + 14 * MINUTE]), [T]);
    }

    #[test]
    fn a_sustained_condition_keeps_its_episode_open_past_the_quiet_period() {
        // A decision every minute for 40 minutes: each one extends the episode.
        let sustained: Vec<i64> = (0..40).map(|minute| T + minute * MINUTE).collect();
        assert_eq!(opening(&sustained), [T]);
    }

    #[test]
    fn a_decision_a_whole_quiet_period_after_the_last_opens_a_new_episode() {
        let last = T + 3 * MINUTE;
        assert_eq!(
            opening(&[T, last, last + 15 * MINUTE - 1, last + 30 * MINUTE]),
            [T, last + 30 * MINUTE]
        );
        assert_eq!(opening(&[T, T + 15 * MINUTE]), [T, T + 15 * MINUTE]);
    }

    #[test]
    fn the_quiet_period_counts_from_the_last_decision_not_the_first() {
        // 20 minutes after the first decision but 7 after the second: still the same episode.
        assert_eq!(opening(&[T, T + 13 * MINUTE, T + 20 * MINUTE]), [T]);
        assert_eq!(
            opening(&[T, T + 13 * MINUTE, T + 28 * MINUTE]),
            [T, T + 28 * MINUTE]
        );
    }
}
