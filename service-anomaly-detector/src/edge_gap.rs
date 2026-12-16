//! The edge gap rule of the `robust_z` method (`.claude/decisions/architecture.md`, 2026-12-16,
//! "Step 5 detects network faults from the traces"): a network fault on a component shows on
//! the calls to and from it as time the caller waits that the callee did not spend.
//!
//! - A call is a client span of the caller and the server span of the callee that names it as
//!   its parent (`TraceSpan::is_client`, `TraceSpan::is_callee`). Its gap is the client
//!   span's duration minus the server span's, on the edge caller > callee (their `cmdb_id`s).
//!   A client span pairs with every server span that names it, a server span with its one
//!   parent: the offline profile's join on the ids (2026-12-15), whatever the trace.
//! - A span is available at its end, and the two spans of a call come in either order. Each
//!   waits for its pair while the replay clock is at most `pairing_minutes` after the clock it
//!   was read at; past that it is dropped. A span dropped without ever having been paired is
//!   counted (`unpaired_spans`, in the log of the end of a run): a callee without traces (a
//!   database) leaves its callers' client spans unpaired. A client span waits after its first
//!   pairing too, for the server spans that come later.
//! - A call is known when the later of its two spans is read: it counts in the minute of the
//!   replay clock then (UTC minutes), which in a replay is the minute of that span's available
//!   time.
//! - A minute is judged once, when the replay clock reaches its end, whatever the row that
//!   brings it there: a row of any signal, or none for minutes, the clock moving on. An edge
//!   with at least `min_calls` calls in the minute crosses when the mean of their gaps is at or
//!   above `limit_ms`. A component is named when at least `min_edges` crossing edges have it as
//!   caller or callee and no other component has as many: a tie names nothing. The decision
//!   is at the clock that closed the minute, with the rule's `family`.
//! - The end marker judges nothing (the replay contract: it carries no telemetry and is the
//!   window's end): the minute still open at the end of a run is never judged, and the spans
//!   still waiting are not counted as dropped.
//!
//! The decision goes through the episodes of the method (`robust_z.rs`). The pairing and the
//! calls of each minute (`Pairing`) are also what the inbound gap of the rule levels reads
//! (`rule_levels.rs`): one definition of a call. Nothing here reads the wall clock; the maps
//! are ordered.

use std::collections::{BTreeMap, VecDeque};

use serde::Deserialize;
use serde_json::{Value as Json, json};

use crate::consumer::rfc3339;
use crate::message::TraceSpan;
use crate::robust_z::{Decision, MS_PER_MINUTE, ParamsError, count, minute_of, name, positive};

/// The rule of the edge gap decisions, in their evidence.
const RULE: &str = "edge_gap";

/// The `[detector.edge_gap]` table of a `robust_z` experiment.
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeGapParams {
    /// The family its decisions carry; neither a family of `families` nor a rise rule's.
    pub family: String,
    /// The mean gap of an edge's calls in a minute at or above which it crosses, in
    /// milliseconds; above 0.
    pub limit_ms: f64,
    /// Calls of an edge in a minute before its mean is judged; at least 1.
    pub min_calls: u32,
    /// Crossing edges of a minute that must share a component to name it; at least 1.
    pub min_edges: u32,
    /// How long a span waits for its pair, in replay minutes; at least 1.
    pub pairing_minutes: u32,
}

/// The table as written, every value checked by `TryFrom` so that a refusal names its key.
#[derive(Deserialize)]
#[serde(
    deny_unknown_fields,
    expecting = "edge_gap as a table of family, limit_ms, min_calls, min_edges and pairing_minutes"
)]
pub(crate) struct RawEdgeGap {
    family: Json,
    limit_ms: Json,
    min_calls: Json,
    min_edges: Json,
    pairing_minutes: Json,
}

impl TryFrom<RawEdgeGap> for EdgeGapParams {
    type Error = ParamsError;

    fn try_from(raw: RawEdgeGap) -> Result<Self, ParamsError> {
        Ok(Self {
            family: name(&raw.family, "edge_gap.family")?,
            limit_ms: positive(&raw.limit_ms, "edge_gap.limit_ms")?,
            min_calls: count(&raw.min_calls, "edge_gap.min_calls", 1)?,
            min_edges: count(&raw.min_edges, "edge_gap.min_edges", 1)?,
            pairing_minutes: count(&raw.pairing_minutes, "edge_gap.pairing_minutes", 1)?,
        })
    }
}

/// One span of a call, waiting for or holding its pair.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Side {
    /// Its component, as an index in `EdgeGap::components`.
    component: usize,
    duration_ms: i64,
    /// The replay clock when it was read.
    read_ms: i64,
}

/// A client span waiting for the server spans that name it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Client {
    side: Side,
    paired: bool,
}

/// What an entry of the queue of waiting spans points at.
#[derive(Clone, Debug, PartialEq)]
enum Waiting {
    /// A client span, by its `span_id`.
    Client(String),
    /// The server spans waiting for the client span of this `span_id`.
    Servers(String),
}

/// The calls of one edge in the open minute.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Calls {
    pub(crate) gap_sum_ms: i64,
    pub(crate) count: u32,
}

/// A crossing edge of a judged minute.
#[derive(Clone, Debug, PartialEq)]
struct Crossing {
    caller: usize,
    callee: usize,
    mean_gap_ms: f64,
    calls: u32,
}

impl Crossing {
    /// The components it is shared by: its caller and its callee, once for an edge from a
    /// component to itself.
    fn ends(&self) -> impl Iterator<Item = usize> {
        let callee = (self.callee != self.caller).then_some(self.callee);
        std::iter::once(self.caller).chain(callee)
    }
}

/// The open minute and its calls, as (caller, callee, mean gap, calls).
#[cfg(test)]
type OpenCalls<'a> = (Option<i64>, Vec<(&'a str, &'a str, f64, u32)>);

/// A closed minute: its start, and the calls of each (caller, callee) edge in it, the
/// components as indices (`Pairing::component_name`).
pub(crate) type MinuteCalls = (i64, BTreeMap<(usize, usize), Calls>);

/// The spans waiting for their pair and the calls of each edge in the open minute: what the
/// edge gap rule judges, `P` being its parameters (`EdgeGap`), and what the inbound gap of the
/// rule levels reads, `P` being `()` (`rule_levels.rs`). One pairing, two readers.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Pairing<P> {
    params: P,
    pairing_ms: i64,
    /// The `cmdb_id` of each component seen, in order of first sight: the edges hold indices.
    components: Vec<String>,
    index_of: BTreeMap<String, usize>,
    /// Client spans by `span_id`.
    clients: BTreeMap<String, Client>,
    /// Server spans by the `span_id` of the client span they wait for.
    servers: BTreeMap<String, Vec<Side>>,
    /// (clock when read, what waits), in the order read: the clock never goes back.
    queue: VecDeque<(i64, Waiting)>,
    unpaired: u64,
    /// The start of the minute the calls are counted in; None before the first call after a
    /// judged minute.
    minute: Option<i64>,
    /// (caller, callee) to the calls of the open minute.
    calls: BTreeMap<(usize, usize), Calls>,
}

/// The edge gap rule: the pairing, judged by its parameters.
pub(crate) type EdgeGap = Pairing<EdgeGapParams>;

impl EdgeGap {
    pub(crate) fn new(params: &EdgeGapParams) -> Self {
        Pairing::with(params.clone(), params.pairing_minutes)
    }

    /// The decision on the open minute when `clock_ms` has reached its end; the spans waiting
    /// longer than the pairing are dropped first.
    pub(crate) fn advance(&mut self, clock_ms: i64) -> Option<Decision> {
        let (minute, calls) = self.close(clock_ms)?;
        self.judge(minute, &calls)
    }
}

impl Pairing<()> {
    /// The pairing alone, its spans waiting `pairing_minutes` for their pair.
    pub(crate) fn calls_only(pairing_minutes: u32) -> Self {
        Pairing::with((), pairing_minutes)
    }
}

impl<P> Pairing<P> {
    fn with(params: P, pairing_minutes: u32) -> Self {
        Self {
            params,
            pairing_ms: i64::from(pairing_minutes) * MS_PER_MINUTE,
            components: Vec::new(),
            index_of: BTreeMap::new(),
            clients: BTreeMap::new(),
            servers: BTreeMap::new(),
            queue: VecDeque::new(),
            unpaired: 0,
            minute: None,
            calls: BTreeMap::new(),
        }
    }

    /// The spans dropped without ever having been paired, in this run.
    pub(crate) fn unpaired_spans(&self) -> u64 {
        self.unpaired
    }

    /// The open minute and its calls when `clock_ms` has reached its end; the spans waiting
    /// longer than the pairing are dropped first.
    pub(crate) fn close(&mut self, clock_ms: i64) -> Option<MinuteCalls> {
        self.expire(clock_ms);
        let minute = self
            .minute
            .filter(|minute| clock_ms >= minute.saturating_add(MS_PER_MINUTE))?;
        self.minute = None;
        Some((minute, std::mem::take(&mut self.calls)))
    }

    /// The `cmdb_id` of component `index` of a closed minute.
    pub(crate) fn component_name(&self, index: usize) -> Option<&str> {
        self.components.get(index).map(String::as_str)
    }

    /// `span`, read at `clock_ms`: paired with what waits for it, then waiting for its pairs.
    pub(crate) fn read(&mut self, span: &TraceSpan, clock_ms: i64) {
        let (callee, client) = (span.is_callee(), span.is_client());
        if !callee && !client {
            return;
        }
        let side = Side {
            component: self.component(&span.cmdb_id),
            duration_ms: span.duration,
            read_ms: clock_ms,
        };
        if callee {
            self.read_server(&span.parent_id, side);
        }
        if client {
            self.read_client(&span.span_id, side);
        }
    }

    /// The index of `cmdb_id`, given at its first sight.
    fn component(&mut self, cmdb_id: &str) -> usize {
        if let Some(index) = self.index_of.get(cmdb_id) {
            return *index;
        }
        let index = self.components.len();
        self.components.push(cmdb_id.to_owned());
        self.index_of.insert(cmdb_id.to_owned(), index);
        index
    }

    /// A server span of the client span `parent_id`: a call when that client span waits, else
    /// it waits for it.
    fn read_server(&mut self, parent_id: &str, server: Side) {
        if let Some(client) = self.clients.get_mut(parent_id) {
            client.paired = true;
            let caller = client.side;
            self.count(caller, server);
            return;
        }
        self.servers
            .entry(parent_id.to_owned())
            .or_default()
            .push(server);
        let waiting = Waiting::Servers(parent_id.to_owned());
        self.queue.push_back((server.read_ms, waiting));
    }

    /// A client span: a call with each server span waiting for it, then it waits for more.
    fn read_client(&mut self, span_id: &str, caller: Side) {
        let servers = self.servers.remove(span_id).unwrap_or_default();
        for server in &servers {
            self.count(caller, *server);
        }
        let client = Client {
            side: caller,
            paired: !servers.is_empty(),
        };
        // An id read twice: the first one is dropped, counted if it never paired.
        if let Some(earlier) = self.clients.insert(span_id.to_owned(), client) {
            self.unpaired += u64::from(!earlier.paired);
        }
        let waiting = Waiting::Client(span_id.to_owned());
        self.queue.push_back((caller.read_ms, waiting));
    }

    /// A call, in the open minute: the minute of the later span's clock, which `close` was
    /// handed before it was read.
    fn count(&mut self, caller: Side, callee: Side) {
        let later = caller.read_ms.max(callee.read_ms);
        self.minute.get_or_insert(minute_of(later));
        let calls = self
            .calls
            .entry((caller.component, callee.component))
            .or_default();
        let gap = caller.duration_ms.saturating_sub(callee.duration_ms);
        calls.gap_sum_ms = calls.gap_sum_ms.saturating_add(gap);
        calls.count = calls.count.saturating_add(1);
    }

    /// Drops what has waited longer than the pairing at `clock_ms`, counting the spans never
    /// paired.
    fn expire(&mut self, clock_ms: i64) {
        while let Some((read_ms, waiting)) = self.next_expired(clock_ms) {
            match waiting {
                Waiting::Client(span_id) => self.drop_client(&span_id, read_ms),
                Waiting::Servers(parent_id) => self.drop_servers(&parent_id, clock_ms),
            }
        }
    }

    /// The oldest entry of the queue, taken out when it has waited longer than the pairing at
    /// `clock_ms`.
    fn next_expired(&mut self, clock_ms: i64) -> Option<(i64, Waiting)> {
        let (read_ms, _) = self.queue.front()?;
        if clock_ms.saturating_sub(*read_ms) <= self.pairing_ms {
            return None;
        }
        self.queue.pop_front()
    }

    /// The client span `span_id` read at `read_ms` has waited longer than the pairing, unless
    /// that id was read again since: the later span then waits on.
    fn drop_client(&mut self, span_id: &str, read_ms: i64) {
        let expired = self
            .clients
            .get(span_id)
            .is_some_and(|client| client.side.read_ms == read_ms);
        if expired && let Some(client) = self.clients.remove(span_id) {
            self.unpaired += u64::from(!client.paired);
        }
    }

    /// The server spans waiting for `parent_id` longer than the pairing at `clock_ms`: none
    /// was paired, as a pairing takes them out.
    fn drop_servers(&mut self, parent_id: &str, clock_ms: i64) {
        let Some(servers) = self.servers.get_mut(parent_id) else {
            return;
        };
        let before = servers.len();
        let pairing_ms = self.pairing_ms;
        servers.retain(|server| clock_ms.saturating_sub(server.read_ms) <= pairing_ms);
        self.unpaired += (before - servers.len()) as u64;
        if servers.is_empty() {
            self.servers.remove(parent_id);
        }
    }
}

impl EdgeGap {
    /// The decision on the calls of `minute`: the component the most crossing edges share,
    /// when they are `min_edges` or more and no other component is shared by as many.
    fn judge(&self, minute: i64, calls: &BTreeMap<(usize, usize), Calls>) -> Option<Decision> {
        let crossing = self.crossing(calls);
        let mut shared: BTreeMap<usize, u32> = BTreeMap::new();
        for component in crossing.iter().flat_map(Crossing::ends) {
            *shared.entry(component).or_default() += 1;
        }
        let most = shared.values().copied().max()?;
        let mut leaders = shared.iter().filter(|(_, edges)| **edges == most);
        let (named, _) = leaders.next()?;
        if most < self.params.min_edges || leaders.next().is_some() {
            return None;
        }
        Some(Decision {
            component: self.components.get(*named)?.clone(),
            family: self.params.family.clone(),
            evidence: self.evidence(minute, &crossing),
        })
    }

    /// The edges of `calls` with `min_calls` calls or more whose mean gap reaches the limit.
    fn crossing(&self, calls: &BTreeMap<(usize, usize), Calls>) -> Vec<Crossing> {
        calls
            .iter()
            .filter(|(_, calls)| calls.count >= self.params.min_calls)
            .map(|((caller, callee), calls)| Crossing {
                caller: *caller,
                callee: *callee,
                mean_gap_ms: calls.gap_sum_ms as f64 / f64::from(calls.count),
                calls: calls.count,
            })
            .filter(|edge| edge.mean_gap_ms >= self.params.limit_ms)
            .collect()
    }

    /// The minute, every crossing edge of it in name order, and the parameters.
    fn evidence(&self, minute: i64, crossing: &[Crossing]) -> Json {
        let name = |index: usize| self.components.get(index).map_or("", String::as_str);
        let mut edges: Vec<(&str, &str, &Crossing)> = crossing
            .iter()
            .map(|edge| (name(edge.caller), name(edge.callee), edge))
            .collect();
        edges.sort_by(|left, right| (left.0, left.1).cmp(&(right.0, right.1)));
        let edges: Vec<Json> = edges
            .into_iter()
            .map(|(caller, callee, edge)| {
                json!({"caller": caller, "callee": callee, "mean_gap_ms": edge.mean_gap_ms,
                       "calls": edge.calls})
            })
            .collect();
        json!({
            "family": self.params.family,
            "rule": RULE,
            "minute": rfc3339(minute),
            "edges": edges,
            "limit_ms": self.params.limit_ms,
            "min_calls": self.params.min_calls,
            "min_edges": self.params.min_edges,
        })
    }

    /// The calls of the open minute, as (caller, callee, mean gap, calls), and that minute.
    #[cfg(test)]
    fn open_calls(&self) -> OpenCalls<'_> {
        let calls = self
            .calls
            .iter()
            .map(|((caller, callee), calls)| {
                (
                    self.components[*caller].as_str(),
                    self.components[*callee].as_str(),
                    calls.gap_sum_ms as f64 / f64::from(calls.count),
                    calls.count,
                )
            })
            .collect();
        (self.minute, calls)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::detector::{DetectorConfig, Fired};
    use crate::message::{Payload, ReplayMessage, Row};
    use crate::robust_z::tests::{
        MINUTE, SECOND, T, TOMCAT, USER_TIME, config_of, feed, metric, params, refused, section,
    };
    use crate::robust_z::{EpisodeKey, RobustZ, RobustZParams};

    pub(crate) const IG01: &str = "IG01";
    pub(crate) const IG02: &str = "IG02";
    pub(crate) const TOMCAT02: &str = "Tomcat02";
    pub(crate) const MG01: &str = "MG01";
    const TRACE: &str = "gw0120210304100000238824";

    /// An experiment's canonical JSON with the edge gap rule of `edge_gap_params`.
    pub(crate) const EDGE_GAP_EXPERIMENT: &str = r#"{"detector":{"agreeing_series":2,"agreement_minutes":3,"algorithm":"robust_z","edge_gap":{"family":"network","limit_ms":500.0,"min_calls":10,"min_edges":2,"pairing_minutes":10},"episode_key":"component_family","families":{"cpu":["_JVM_CPULoad"]},"min_history_minutes":30,"min_points":10,"quiet_minutes":15,"window_minutes":60,"z_min":10.0},"name":"x"}"#;

    pub(crate) fn edge_gap_params() -> EdgeGapParams {
        EdgeGapParams {
            family: "network".into(),
            limit_ms: 500.0,
            min_calls: 10,
            min_edges: 2,
            pairing_minutes: 10,
        }
    }

    // The table.

    fn edge_gap_table() -> Json {
        json!({"family": "network", "limit_ms": 500.0, "min_calls": 10, "min_edges": 2,
               "pairing_minutes": 10})
    }

    fn with_edge_gap_key(key: &str, value: Option<Json>) -> Json {
        let mut table = edge_gap_table();
        match value {
            Some(value) => table[key] = value,
            None => drop(table.as_object_mut().unwrap().remove(key)),
        }
        table
    }

    fn read_edge_gap(section: &Json) -> Option<EdgeGapParams> {
        match config_of(section) {
            Ok(Some(DetectorConfig::RobustZ(read))) => read.edge_gap,
            other => panic!("{section}: expected robust_z, got {other:?}"),
        }
    }

    #[test]
    fn the_edge_gap_table_is_read_with_its_values_and_is_optional() {
        let section = section(&[("edge_gap", Some(edge_gap_table()))]);
        assert_eq!(read_edge_gap(&section), Some(edge_gap_params()));
        assert_eq!(read_edge_gap(&crate::robust_z::tests::section(&[])), None);
    }

    #[test]
    fn each_invalid_edge_gap_value_is_refused_naming_its_key() {
        let invalid = [
            (
                "limit_ms",
                vec![json!(0), json!(-1.5), json!("500"), json!(null)],
            ),
            ("min_calls", vec![json!(0), json!(1.5), json!("10")]),
            ("min_edges", vec![json!(0), json!(-1)]),
            ("pairing_minutes", vec![json!(0), json!(4_294_967_296_u64)]),
            ("family", vec![json!(""), json!(3), json!(null)]),
        ];
        let cases = invalid
            .into_iter()
            .flat_map(|(key, values)| values.into_iter().map(move |value| (key, value)));
        for (key, value) in cases {
            let table = with_edge_gap_key(key, Some(value.clone()));
            let message = refused(&[("edge_gap", Some(table))]);
            let expected = format!("edge_gap.{key} = {value}: expected");
            assert!(message.starts_with(&expected), "{message}");
        }
    }

    #[test]
    fn the_lowest_edge_gap_values_allowed_are_accepted() {
        let table = json!({"family": "n", "limit_ms": 0.001, "min_calls": 1, "min_edges": 1,
                           "pairing_minutes": 1});
        let read = read_edge_gap(&section(&[("edge_gap", Some(table))])).unwrap();
        let values = (
            read.limit_ms,
            read.min_calls,
            read.min_edges,
            read.pairing_minutes,
        );
        assert_eq!(values, (0.001, 1, 1, 1));
    }

    #[test]
    fn an_unknown_or_missing_edge_gap_key_or_a_table_of_another_form_is_refused() {
        let table = with_edge_gap_key("limit_mss", Some(json!(500)));
        let message = refused(&[("edge_gap", Some(table))]);
        assert!(message.contains("unknown field `limit_mss`"), "{message}");
        let message = refused(&[("edge_gap", Some(with_edge_gap_key("min_edges", None)))]);
        assert!(message.contains("missing field `min_edges`"), "{message}");
        for table in [json!(null), json!(500)] {
            let message = refused(&[("edge_gap", Some(table))]);
            let expected = "expected edge_gap as a table of family, limit_ms, min_calls, \
                            min_edges and pairing_minutes";
            assert!(message.ends_with(expected), "{message}");
        }
    }

    #[test]
    fn an_edge_gap_family_of_families_or_of_the_rise_rule_is_refused() {
        let taken = with_edge_gap_key("family", Some(json!("cpu")));
        let message = refused(&[("edge_gap", Some(taken))]);
        assert!(
            message.starts_with(
                "edge_gap.family = cpu is the name of a family of families: expected another name"
            ),
            "{message}"
        );
        let rise = json!({"family": "disk_fill", "suffix": "_FSFree", "rise_min": 5.0,
                          "within_minutes": 5});
        let taken = with_edge_gap_key("family", Some(json!("disk_fill")));
        let message = refused(&[
            ("rise", Some(rise.clone())),
            ("edge_gap", Some(taken.clone())),
        ]);
        assert!(
            message.starts_with(
                "edge_gap.family = disk_fill is the family of the rise rule: expected another name"
            ),
            "{message}"
        );
        // The second rule of an array, as the first.
        let rises = json!([{"family": "disk_io", "suffix": "_DSKReadWrite", "rise_min": 20000.0,
                           "within_minutes": 5}, rise]);
        let second = refused(&[("rise", Some(rises)), ("edge_gap", Some(taken))]);
        assert_eq!(second, message);
    }

    // Spans in production shape: numbered by their component, a client span named by a string,
    // a source timestamp in milliseconds, available at its end.

    /// A span of `component` ending at `end_ms` after `duration_ms`.
    pub(crate) fn span_message(
        component: &str,
        (span_id, parent_id): (&str, &str),
        end_ms: i64,
        duration_ms: i64,
    ) -> ReplayMessage {
        let start = end_ms - duration_ms;
        let span = TraceSpan {
            timestamp: start,
            cmdb_id: component.into(),
            parent_id: parent_id.into(),
            span_id: span_id.into(),
            trace_id: TRACE.into(),
            duration: duration_ms,
        };
        let mut message = metric(component, USER_TIME, start, 0.0);
        message.available_time_ms = end_ms;
        message.payload = Payload::Row(Row::TraceSpan(span));
        message
    }

    /// The id of the `n`th client span, in the dataset's format.
    pub(crate) fn client_id(n: usize) -> String {
        format!("369-bcou-st-c514cf3b-{n}@2721")
    }

    /// The id of the `n`th numbered span.
    pub(crate) fn numbered(n: usize) -> String {
        format!("{}", 21_030_400_016_288_654_732_u128 + n as u128)
    }

    /// The client span of call `n` of `caller`, ending at `end_ms`.
    pub(crate) fn client(caller: &str, n: usize, end_ms: i64, duration_ms: i64) -> ReplayMessage {
        let parent = numbered(1_000_000 + n);
        span_message(caller, (&client_id(n), &parent), end_ms, duration_ms)
    }

    /// The server span of call `n` on `callee`, ending at `end_ms`.
    pub(crate) fn server(callee: &str, n: usize, end_ms: i64, duration_ms: i64) -> ReplayMessage {
        span_message(callee, (&numbered(n), &client_id(n)), end_ms, duration_ms)
    }

    /// Call `n` from `caller` to `callee` ending at `end_ms` with a gap of `gap_ms`: the server
    /// span, 40 ms long, ends 1 ms before the client span; in the order available.
    pub(crate) fn call(
        (caller, callee): (&str, &str),
        n: usize,
        end_ms: i64,
        gap_ms: i64,
    ) -> [ReplayMessage; 2] {
        [
            server(callee, n, end_ms - 1, 40),
            client(caller, n, end_ms, 40 + gap_ms),
        ]
    }

    /// `count` calls of `edge` in the minute from `minute`, a second apart from its 5th
    /// second, numbered from `first`, each with a gap of `gap_ms`.
    pub(crate) fn calls(
        edge: (&str, &str),
        minute: i64,
        (first, count): (usize, usize),
        gap_ms: i64,
    ) -> Vec<ReplayMessage> {
        (0..count)
            .flat_map(|index| {
                let end = minute + 5 * SECOND + index as i64 * SECOND;
                call(edge, first + index, end, gap_ms)
            })
            .collect()
    }

    /// `messages` in available-time order, stable.
    pub(crate) fn in_order(mut messages: Vec<ReplayMessage>) -> Vec<ReplayMessage> {
        messages.sort_by_key(|message| message.available_time_ms);
        messages
    }

    fn rule() -> EdgeGap {
        EdgeGap::new(&edge_gap_params())
    }

    /// The span `message` carries, if any.
    pub(crate) fn span_of(message: &ReplayMessage) -> Option<&TraceSpan> {
        match &message.payload {
            Payload::Row(Row::TraceSpan(span)) => Some(span),
            _ => None,
        }
    }

    /// What `rule` decides on `messages`, each read at its available time.
    fn drive(rule: &mut EdgeGap, messages: &[ReplayMessage]) -> Vec<Decision> {
        let mut decisions = Vec::new();
        for message in messages {
            let clock = message.available_time_ms;
            decisions.extend(rule.advance(clock));
            span_of(message)
                .into_iter()
                .for_each(|span| rule.read(span, clock));
        }
        decisions
    }

    // Pairing.

    #[test]
    fn a_call_pairs_whichever_of_its_two_spans_comes_first() {
        let mut server_first = rule();
        let messages = [
            server(TOMCAT, 1, T + 10_000, 40),
            client(IG01, 1, T + 10_001, 640),
        ];
        drive(&mut server_first, &messages);
        let expected = (Some(T), vec![(IG01, TOMCAT, 600.0, 1)]);
        assert_eq!(server_first.open_calls(), expected);
        let mut client_first = rule();
        let messages = [
            client(IG01, 1, T + 10_000, 640),
            server(TOMCAT, 1, T + 10_000, 40),
        ];
        drive(&mut client_first, &messages);
        assert_eq!(client_first.open_calls(), expected);
        assert_eq!((server_first.unpaired, client_first.unpaired), (0, 0));
    }

    #[test]
    fn a_client_span_pairs_with_every_server_span_naming_it_before_or_after_it() {
        let mut rule = rule();
        let messages = [
            server(TOMCAT, 1, T + 10_000, 40),
            client(IG01, 1, T + 10_001, 640),
            server(TOMCAT02, 1, T + 10_002, 140),
        ];
        drive(&mut rule, &messages);
        let pairs = vec![(IG01, TOMCAT, 600.0, 1), (IG01, TOMCAT02, 500.0, 1)];
        assert_eq!(rule.open_calls(), (Some(T), pairs));
    }

    #[test]
    fn spans_of_no_call_are_not_kept() {
        let mut rule = rule();
        let inner = span_message(TOMCAT, (&numbered(7), &numbered(6)), T + 10_000, 3);
        let root = span_message(IG01, (&numbered(8), &numbered(8)), T + 10_000, 30);
        drive(&mut rule, &[inner, root]);
        assert_eq!(rule.open_calls(), (None, vec![]));
        assert!(rule.clients.is_empty() && rule.servers.is_empty() && rule.queue.is_empty());
        assert!(rule.components.is_empty(), "{:?}", rule.components);
    }

    #[test]
    fn a_span_waits_pairing_minutes_for_its_pair_bound_included() {
        for (alone, pair) in [
            (
                client(IG01, 1, T, 640),
                server(TOMCAT, 1, T + 10 * MINUTE, 40),
            ),
            (
                server(TOMCAT, 1, T, 40),
                client(IG01, 1, T + 10 * MINUTE, 640),
            ),
        ] {
            let mut rule = rule();
            drive(&mut rule, &[alone, pair]);
            let calls = rule.open_calls().1;
            assert_eq!(calls, [(IG01, TOMCAT, 600.0, 1)]);
            assert_eq!(rule.unpaired, 0);
        }
    }

    #[test]
    fn a_span_unpaired_longer_than_pairing_minutes_is_dropped_and_counted() {
        let late = T + 10 * MINUTE + 1;
        for (alone, pair) in [
            (client(IG01, 1, T, 640), server(TOMCAT, 1, late, 40)),
            (server(TOMCAT, 1, T, 40), client(IG01, 1, late, 640)),
        ] {
            let mut rule = rule();
            drive(&mut rule, &[alone, pair]);
            assert_eq!(rule.open_calls(), (None, vec![]));
            assert_eq!(rule.unpaired_spans(), 1);
            // The late one waits in its turn, and goes unpaired too.
            assert_eq!(rule.advance(late + 10 * MINUTE + 1), None);
            assert_eq!(rule.unpaired_spans(), 2);
            assert!(rule.clients.is_empty() && rule.servers.is_empty());
            assert!(rule.queue.is_empty());
        }
    }

    #[test]
    fn a_client_id_read_twice_drops_the_first_counted_only_when_it_never_paired() {
        let mut rule = rule();
        drive(
            &mut rule,
            &[
                client(IG01, 1, T, 640),
                client(IG01, 1, T + 5 * MINUTE, 640),
            ],
        );
        assert_eq!(rule.unpaired_spans(), 1, "the first of id 1 never paired");
        let messages = [
            server(TOMCAT, 2, T + 5 * MINUTE, 40),
            client(IG01, 2, T + 5 * MINUTE + 1, 640),
            client(IG01, 2, T + 6 * MINUTE, 640),
        ];
        drive(&mut rule, &messages);
        assert_eq!(rule.unpaired_spans(), 1, "the first of id 2 paired");
        // The first one's turn to expire leaves the second waiting: it still pairs.
        rule.advance(T + 10 * MINUTE + 1);
        drive(&mut rule, &[server(TOMCAT, 1, T + 11 * MINUTE, 40)]);
        let (_, calls) = rule.open_calls();
        assert_eq!(
            calls,
            [(IG01, TOMCAT, 600.0, 1)],
            "id 1 in the minute from T + 11"
        );
        assert_eq!(rule.unpaired_spans(), 1);
    }

    #[test]
    fn server_spans_waiting_for_one_parent_expire_each_at_its_own_time() {
        let mut rule = rule();
        let messages = [
            server(TOMCAT, 1, T, 40),
            server(TOMCAT02, 1, T + 5 * MINUTE, 40),
        ];
        drive(&mut rule, &messages);
        assert_eq!(rule.advance(T + 10 * MINUTE + 1), None);
        assert_eq!(rule.unpaired_spans(), 1, "the older one");
        drive(&mut rule, &[client(IG01, 1, T + 12 * MINUTE, 640)]);
        let (_, calls) = rule.open_calls();
        assert_eq!(calls, [(IG01, TOMCAT02, 600.0, 1)]);
        assert_eq!(rule.unpaired_spans(), 1);
    }

    #[test]
    fn a_client_span_paired_once_is_dropped_uncounted_after_the_pairing() {
        let mut rule = rule();
        drive(&mut rule, &call((IG01, TOMCAT), 1, T + 10_000, 600));
        rule.advance(T + 10_000 + 10 * MINUTE + 1);
        assert_eq!(rule.unpaired_spans(), 0);
        assert!(rule.clients.is_empty() && rule.queue.is_empty());
    }

    #[test]
    fn a_gap_counts_in_the_minute_its_later_span_is_read() {
        let mut rule = rule();
        let messages = [
            server(TOMCAT, 1, T + 50 * SECOND, 40),
            client(IG01, 1, T + 70 * SECOND, 640),
        ];
        drive(&mut rule, &messages);
        let expected = (Some(T + MINUTE), vec![(IG01, TOMCAT, 600.0, 1)]);
        assert_eq!(rule.open_calls(), expected);
    }

    // The minute and the naming.

    /// Ten calls of 600 ms of gap on each of `edges` in the minute from T.
    fn slow(edges: &[(&str, &str)]) -> Vec<ReplayMessage> {
        let all = edges
            .iter()
            .enumerate()
            .flat_map(|(index, edge)| calls(*edge, T, (index * 100, 10), 600))
            .collect();
        in_order(all)
    }

    /// The component `rule` names when the clock reaches the end of the minute from T, after
    /// `messages`.
    fn named(rule: &mut EdgeGap, messages: &[ReplayMessage]) -> Option<String> {
        assert_eq!(drive(rule, messages), []);
        rule.advance(T + MINUTE).map(|decision| decision.component)
    }

    #[test]
    fn two_crossing_edges_sharing_a_component_name_it() {
        let messages = slow(&[(IG01, TOMCAT), (IG02, TOMCAT)]);
        assert_eq!(named(&mut rule(), &messages).as_deref(), Some(TOMCAT));
    }

    #[test]
    fn a_single_crossing_edge_names_nothing_even_with_one_edge_enough() {
        let messages = slow(&[(IG01, TOMCAT)]);
        assert_eq!(named(&mut rule(), &messages), None, "under min_edges");
        let mut params = edge_gap_params();
        params.min_edges = 1;
        let tie = named(&mut EdgeGap::new(&params), &messages);
        assert_eq!(tie, None, "its caller and its callee tie");
    }

    #[test]
    fn a_tie_between_two_components_names_nothing() {
        let messages = slow(&[(IG01, TOMCAT), (IG01, TOMCAT02), (IG02, TOMCAT)]);
        assert_eq!(named(&mut rule(), &messages), None);
    }

    #[test]
    fn the_component_shared_by_most_crossing_edges_is_named() {
        let messages = slow(&[(IG01, TOMCAT), (IG02, TOMCAT), (TOMCAT, MG01)]);
        assert_eq!(named(&mut rule(), &messages).as_deref(), Some(TOMCAT));
        let mut params = edge_gap_params();
        params.min_edges = 3;
        let two = slow(&[(IG01, TOMCAT), (IG02, TOMCAT)]);
        assert_eq!(named(&mut EdgeGap::new(&params), &two), None, "3 needed");
    }

    #[test]
    fn an_edge_crosses_with_min_calls_calls_and_not_one_fewer() {
        let mut messages = calls((IG01, TOMCAT), T, (0, 10), 600);
        messages.extend(calls((IG02, TOMCAT), T, (100, 9), 600));
        let messages = in_order(messages);
        assert_eq!(named(&mut rule(), &messages), None);
        let mut params = edge_gap_params();
        params.min_calls = 9;
        let named = named(&mut EdgeGap::new(&params), &messages);
        assert_eq!(named.as_deref(), Some(TOMCAT));
    }

    #[test]
    fn a_mean_gap_exactly_at_the_limit_crosses_and_just_under_does_not() {
        let mut messages = calls((IG01, TOMCAT), T, (0, 10), 500);
        messages.extend(calls((IG02, TOMCAT), T, (100, 9), 500));
        let mut at_limit = messages.clone();
        at_limit.extend(calls((IG02, TOMCAT), T + 40 * SECOND, (200, 1), 500));
        let named_at_limit = named(&mut rule(), &in_order(at_limit));
        assert_eq!(named_at_limit.as_deref(), Some(TOMCAT));
        // One call 1 ms shorter: a mean of 499.9.
        messages.extend(calls((IG02, TOMCAT), T + 40 * SECOND, (200, 1), 499));
        assert_eq!(named(&mut rule(), &in_order(messages)), None);
    }

    #[test]
    fn a_minute_is_judged_once_when_the_clock_reaches_its_end() {
        let mut rule = rule();
        assert_eq!(
            drive(&mut rule, &slow(&[(IG01, TOMCAT), (IG02, TOMCAT)])),
            []
        );
        assert_eq!(rule.advance(T + MINUTE - 1), None, "not yet");
        assert!(rule.advance(T + MINUTE).is_some());
        assert_eq!(rule.advance(T + MINUTE), None, "judged");
        assert_eq!(rule.advance(T + 5 * MINUTE), None, "judged");
        assert_eq!(rule.open_calls(), (None, vec![]));
    }

    /// The test parameters with the edge gap rule, grouped by component and family.
    pub(crate) fn method_params() -> RobustZParams {
        let mut params = params();
        params.episode_key = EpisodeKey::ComponentFamily;
        params.edge_gap = Some(edge_gap_params());
        params
    }

    /// (detected at, component) of each of `fired`.
    pub(crate) fn when_and_where(fired: &[Fired]) -> Vec<(i64, Option<&str>)> {
        fired
            .iter()
            .map(|fired| (fired.detected_at_ms, fired.component.as_deref()))
            .collect()
    }

    #[test]
    fn a_row_of_another_signal_closes_the_minute_at_its_clock() {
        let mut method = RobustZ::new(&method_params());
        let mut messages = slow(&[(IG01, TOMCAT), (IG02, TOMCAT)]);
        messages.push(metric(MG01, USER_TIME, T + MINUTE - 1, 40.0));
        assert_eq!(feed(&mut method, &messages), []);
        let closing = metric(MG01, USER_TIME, T + 95 * SECOND, 40.0);
        let fired = feed(&mut method, &[closing]);
        assert_eq!(when_and_where(&fired), [(T + 95 * SECOND, Some(TOMCAT))]);
    }

    #[test]
    fn edge_gap_evidence_names_the_rule_the_minute_the_crossing_edges_and_the_parameters() {
        let mut method = RobustZ::new(&method_params());
        let mut messages = slow(&[(IG01, TOMCAT), (IG02, TOMCAT), (TOMCAT02, MG01)]);
        messages.extend(calls((IG01, TOMCAT02), T, (300, 9), 900));
        let mut messages = in_order(messages);
        messages.push(metric(MG01, USER_TIME, T + MINUTE, 40.0));
        let fired = feed(&mut method, &messages);
        let edge = |caller: &str, callee: &str| json!({"caller": caller, "callee": callee, "mean_gap_ms": 600.0, "calls": 10});
        let expected = json!({
            "family": "network",
            "rule": "edge_gap",
            "episode_key": "component_family",
            "minute": "2021-03-04T02:00:00.000Z",
            "edges": [edge(IG01, TOMCAT), edge(IG02, TOMCAT), edge(TOMCAT02, MG01)],
            "limit_ms": 500.0,
            "min_calls": 10,
            "min_edges": 2,
        });
        assert_eq!(when_and_where(&fired), [(T + MINUTE, Some(TOMCAT))]);
        assert_eq!(fired[0].evidence, expected);
    }

    #[test]
    fn the_unpaired_spans_are_read_back_through_the_method() {
        let mut method = RobustZ::new(&method_params());
        assert_eq!(method.unpaired_spans(), Some(0));
        let messages = [
            client(IG01, 1, T, 640),
            metric(MG01, USER_TIME, T + 11 * MINUTE, 4.0),
        ];
        feed(&mut method, &messages);
        assert_eq!(method.unpaired_spans(), Some(1));
        assert_eq!(RobustZ::new(&params()).unpaired_spans(), None);
    }

    #[test]
    fn the_same_spans_give_the_same_detections() {
        let mut messages = slow(&[(IG01, TOMCAT), (IG02, TOMCAT)]);
        let later: Vec<ReplayMessage> = slow(&[(TOMCAT, MG01), (TOMCAT02, MG01)])
            .into_iter()
            .map(|mut message| {
                message.available_time_ms += 30 * MINUTE;
                message
            })
            .collect();
        messages.extend(later);
        messages.push(metric(MG01, USER_TIME, T + 40 * MINUTE, 40.0));
        let first = feed(&mut RobustZ::new(&method_params()), &messages);
        assert_eq!(first.len(), 2, "{first:?}");
        let again = feed(&mut RobustZ::new(&method_params()), &messages);
        assert_eq!(format!("{again:?}"), format!("{first:?}"));
    }
}
