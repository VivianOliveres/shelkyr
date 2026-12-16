//! The messages of the replay topic and their decoder.
//!
//! The schema is the replayer's own file, compiled in: the service and the replayer of one
//! commit read the same bytes (`.claude/decisions/architecture.md`, 2026-11-27). A value is
//! in the Confluent wire format: the magic byte 0, the schema id as four big-endian bytes,
//! the Avro binary body (`pipelines/src/replayer/contract.py`).

use apache_avro::Schema;
use apache_avro::reader::datum::GenericDatumReader;
use apache_avro::types::Value;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::sync::LazyLock;

/// Path of the schema from the repository root, for messages.
pub const SCHEMA_PATH: &str = "pipelines/src/replayer/replay_message.avsc";
pub const SCHEMA_TEXT: &str = include_str!("../../pipelines/src/replayer/replay_message.avsc");
/// The SHA-256 of the schema compiled in: of the file's raw bytes, as lowercase hex. The
/// replayer hashes the same file and refuses a run whose service reports another hash: a
/// service built from another schema would misread the bytes without an error.
pub static SCHEMA_SHA256: LazyLock<String> =
    LazyLock::new(|| format!("{:x}", Sha256::digest(SCHEMA_TEXT.as_bytes())));
const MAGIC_BYTE: u8 = 0;
const HEADER_LEN: usize = 5;

/// A telemetry kind, in the order of `contract.SIGNALS`: the tie-break of the stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signal {
    MetricApp,
    MetricContainer,
    LogService,
    TraceSpan,
}

impl Signal {
    pub const ALL: [Signal; 4] = [
        Signal::MetricApp,
        Signal::MetricContainer,
        Signal::LogService,
        Signal::TraceSpan,
    ];

    /// The name of the signal in the stream (`contract.SIGNALS`, the `SignalCounts` fields).
    pub fn name(self) -> &'static str {
        match self {
            Signal::MetricApp => "metric_app",
            Signal::MetricContainer => "metric_container",
            Signal::LogService => "log_service",
            Signal::TraceSpan => "trace_span",
        }
    }
}

/// Messages per signal. A struct, not a map: its order in a log or a status is fixed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SignalCounts {
    pub metric_app: u64,
    pub metric_container: u64,
    pub log_service: u64,
    pub trace_span: u64,
}

impl SignalCounts {
    pub fn get(&self, signal: Signal) -> u64 {
        match signal {
            Signal::MetricApp => self.metric_app,
            Signal::MetricContainer => self.metric_container,
            Signal::LogService => self.log_service,
            Signal::TraceSpan => self.trace_span,
        }
    }

    pub fn increment(&mut self, signal: Signal) {
        let count = match signal {
            Signal::MetricApp => &mut self.metric_app,
            Signal::MetricContainer => &mut self.metric_container,
            Signal::LogService => &mut self.log_service,
            Signal::TraceSpan => &mut self.trace_span,
        };
        *count += 1;
    }

    pub fn total(&self) -> u64 {
        Signal::ALL.iter().map(|signal| self.get(*signal)).sum()
    }
}

/// One message of the replay topic. Times are epoch milliseconds, UTC.
#[derive(Clone, Debug, PartialEq)]
pub struct ReplayMessage {
    pub experiment_id: String,
    pub replay_run_id: String,
    pub event_time_ms: i64,
    /// The replay clock: never decreases along the stream.
    pub available_time_ms: i64,
    pub payload: Payload,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Payload {
    Row(Row),
    Start(ReplayStart),
    End(ReplayEnd),
}

impl Payload {
    /// The name of the message kind, as `contract.py` names it.
    pub fn kind(&self) -> &'static str {
        match self {
            Payload::Row(row) => row.signal().name(),
            Payload::Start(_) => "replay_start",
            Payload::End(_) => "replay_end",
        }
    }
}

/// A telemetry row: one of the four signals.
#[derive(Clone, Debug, PartialEq)]
pub enum Row {
    MetricApp(MetricApp),
    MetricContainer(MetricContainer),
    LogService(LogService),
    TraceSpan(TraceSpan),
}

impl Row {
    pub fn signal(&self) -> Signal {
        match self {
            Row::MetricApp(_) => Signal::MetricApp,
            Row::MetricContainer(_) => Signal::MetricContainer,
            Row::LogService(_) => Signal::LogService,
            Row::TraceSpan(_) => Signal::TraceSpan,
        }
    }

    /// The component (or, for a business KPI, the service) the row is about.
    pub fn component(&self) -> &str {
        match self {
            Row::MetricApp(row) => &row.tc,
            Row::MetricContainer(row) => &row.cmdb_id,
            Row::LogService(row) => &row.cmdb_id,
            Row::TraceSpan(row) => &row.cmdb_id,
        }
    }
}

/// The source `timestamp` of a row is kept as the file had it: read the envelope's times.
#[derive(Clone, Debug, PartialEq)]
pub struct MetricApp {
    pub timestamp: i64,
    pub rr: f64,
    pub sr: f64,
    pub cnt: i64,
    pub mrt: f64,
    pub tc: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MetricContainer {
    pub timestamp: i64,
    pub cmdb_id: String,
    pub kpi_name: String,
    pub value: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LogService {
    pub log_id: String,
    pub timestamp: i64,
    pub cmdb_id: String,
    pub log_name: String,
    pub value: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TraceSpan {
    pub timestamp: i64,
    pub cmdb_id: String,
    pub parent_id: String,
    pub span_id: String,
    pub trace_id: String,
    pub duration: i64,
}

/// The role of a span in a call, told from the formats of its ids as the train-day profile
/// of 2026-12-15 told them (`.claude/decisions/architecture.md`, 2026-12-16): a component
/// numbers the spans it emits, except the client span it opens to call another component,
/// whose id is a string such as `369-bcou-st-...`. The callee's span of that call names it as
/// its parent; an entry span of the system (the IG's root) is its own parent.
impl TraceSpan {
    /// The caller's side of a call: its `span_id` is not a number.
    pub fn is_client(&self) -> bool {
        !is_number(&self.span_id)
    }

    /// An entry span of the system: its `parent_id` is its own `span_id`.
    pub fn is_root(&self) -> bool {
        self.parent_id == self.span_id
    }

    /// The callee's side of a call: its parent is a client span (its `parent_id` is not a
    /// number), and it is not a root.
    pub fn is_callee(&self) -> bool {
        !is_number(&self.parent_id) && !self.is_root()
    }

    /// A server span: a request its component serves, the callee's side of a call or a root.
    pub fn is_server(&self) -> bool {
        self.is_root() || !is_number(&self.parent_id)
    }
}

/// An id made of ASCII digits only, at least one: the profile's `^\d+$` also takes the other
/// Unicode digits, which the ids seen in the profile's outputs do not hold.
fn is_number(id: &str) -> bool {
    !id.is_empty() && id.bytes().all(|byte| byte.is_ascii_digit())
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReplayStart {
    pub experiment_name: String,
    /// Canonical JSON; its SHA-256 gives the experiment id.
    pub experiment_config: String,
    /// Included, on available time. The window's end is not in the start message: a
    /// service learns it from the end marker only (`.claude/decisions/evaluation.md`,
    /// 2026-11-30).
    pub window_start_ms: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReplayEnd {
    /// Messages the replayer published per signal in this run.
    pub counts: SignalCounts,
}

/// The schema the service is built with does not have the shape this code reads.
#[derive(Debug, thiserror::Error)]
pub enum SchemaError {
    #[error("{SCHEMA_PATH} does not parse: {0}")]
    Parse(#[from] apache_avro::Error),
    #[error("{SCHEMA_PATH}: {0}. Expected a record with a `payload` union of known records")]
    Shape(String),
}

/// A message that cannot be decoded: counted and logged, never a panic.
#[derive(Debug, thiserror::Error)]
pub enum DecodeError {
    #[error("message without a value: expected a Confluent-framed Avro body")]
    Empty,
    #[error(
        "value of {len} bytes starting {first:?}: expected the magic byte 0, \
         a four-byte schema id and an Avro body"
    )]
    Framing { len: usize, first: Option<u8> },
    #[error("Avro body does not decode with {SCHEMA_PATH}: {0}")]
    Avro(#[from] apache_avro::Error),
    #[error("{0} byte(s) left after the Avro body: expected none (another schema wrote it?)")]
    TrailingBytes(usize),
    #[error("field `{field}` is {found}: expected {expected}")]
    Shape {
        field: &'static str,
        expected: &'static str,
        found: String,
    },
    #[error("payload union branch {0} is not in {SCHEMA_PATH}")]
    UnknownBranch(u32),
    #[error("count of {signal} is {value}: expected a count >= 0")]
    NegativeCount { signal: &'static str, value: i64 },
}

/// What a branch of the payload union is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Signal(Signal),
    Start,
    End,
}

impl Kind {
    fn of_record(name: &str) -> Option<Kind> {
        Some(match name {
            "MetricApp" => Kind::Signal(Signal::MetricApp),
            "MetricContainer" => Kind::Signal(Signal::MetricContainer),
            "LogService" => Kind::Signal(Signal::LogService),
            "TraceSpan" => Kind::Signal(Signal::TraceSpan),
            "ReplayStart" => Kind::Start,
            "ReplayEnd" => Kind::End,
            _ => return None,
        })
    }
}

/// Decodes values of the replay topic with the compiled-in schema.
pub struct Decoder {
    /// Built once: a reader resolves the schema's names when it is built.
    reader: GenericDatumReader<'static>,
    /// The kind of each branch of the payload union, by branch index.
    kinds: Vec<Kind>,
}

impl Decoder {
    pub fn new() -> Result<Self, SchemaError> {
        Self::from_text(SCHEMA_TEXT)
    }

    fn from_text(text: &str) -> Result<Self, SchemaError> {
        // One decoder lives as long as the process: the reader borrows the schema for that
        // long, hence the leak (a few kilobytes, once).
        let schema: &'static Schema = Box::leak(Box::new(Schema::parse_str(text)?));
        let kinds = payload_kinds(schema)?;
        let reader = GenericDatumReader::builder(schema).build()?;
        Ok(Self { reader, kinds })
    }

    /// The schema id of the frame and the message.
    pub fn decode(&self, value: Option<&[u8]>) -> Result<(u32, ReplayMessage), DecodeError> {
        let value = value.ok_or(DecodeError::Empty)?;
        let (schema_id, mut body) = split_frame(value)?;
        let decoded = self.reader.read_value(&mut body)?;
        if !body.is_empty() {
            return Err(DecodeError::TrailingBytes(body.len()));
        }
        Ok((schema_id, self.message(decoded)?))
    }

    fn message(&self, value: Value) -> Result<ReplayMessage, DecodeError> {
        let mut envelope = Fields::of(value, "ReplayMessage")?;
        let (branch, payload) = envelope.union("payload")?;
        let kind = usize::try_from(branch)
            .ok()
            .and_then(|index| self.kinds.get(index))
            .ok_or(DecodeError::UnknownBranch(branch))?;
        Ok(ReplayMessage {
            experiment_id: envelope.string("experiment_id")?,
            replay_run_id: envelope.string("replay_run_id")?,
            event_time_ms: envelope.timestamp("event_time")?,
            available_time_ms: envelope.timestamp("available_time")?,
            payload: payload_of(*kind, Fields::of(payload, "payload")?)?,
        })
    }
}

fn payload_kinds(schema: &Schema) -> Result<Vec<Kind>, SchemaError> {
    let Schema::Record(envelope) = schema else {
        return Err(SchemaError::Shape("the top level is not a record".into()));
    };
    let union = envelope
        .fields
        .iter()
        .find(|field| field.name == "payload")
        .map(|field| &field.schema);
    let Some(Schema::Union(union)) = union else {
        return Err(SchemaError::Shape("no `payload` union".into()));
    };
    union
        .variants()
        .iter()
        .map(|variant| match variant {
            Schema::Record(record) => Kind::of_record(record.name.name())
                .ok_or_else(|| SchemaError::Shape(format!("unknown record {}", record.name))),
            other => Err(SchemaError::Shape(format!(
                "a branch is not a record: {other:?}"
            ))),
        })
        .collect()
}

fn split_frame(value: &[u8]) -> Result<(u32, &[u8]), DecodeError> {
    match value {
        [MAGIC_BYTE, a, b, c, d, body @ ..] if value.len() > HEADER_LEN => {
            Ok((u32::from_be_bytes([*a, *b, *c, *d]), body))
        }
        _ => Err(DecodeError::Framing {
            len: value.len(),
            first: value.first().copied(),
        }),
    }
}

fn payload_of(kind: Kind, mut fields: Fields) -> Result<Payload, DecodeError> {
    Ok(match kind {
        Kind::Signal(Signal::MetricApp) => Payload::Row(Row::MetricApp(MetricApp {
            timestamp: fields.long("timestamp")?,
            rr: fields.double("rr")?,
            sr: fields.double("sr")?,
            cnt: fields.long("cnt")?,
            mrt: fields.double("mrt")?,
            tc: fields.string("tc")?,
        })),
        Kind::Signal(Signal::MetricContainer) => {
            Payload::Row(Row::MetricContainer(MetricContainer {
                timestamp: fields.long("timestamp")?,
                cmdb_id: fields.string("cmdb_id")?,
                kpi_name: fields.string("kpi_name")?,
                value: fields.double("value")?,
            }))
        }
        Kind::Signal(Signal::LogService) => Payload::Row(Row::LogService(log_service(fields)?)),
        Kind::Signal(Signal::TraceSpan) => Payload::Row(Row::TraceSpan(trace_span(fields)?)),
        Kind::Start => Payload::Start(replay_start(fields)?),
        Kind::End => Payload::End(replay_end(fields)?),
    })
}

fn log_service(mut fields: Fields) -> Result<LogService, DecodeError> {
    Ok(LogService {
        log_id: fields.string("log_id")?,
        timestamp: fields.long("timestamp")?,
        cmdb_id: fields.string("cmdb_id")?,
        log_name: fields.string("log_name")?,
        value: fields.string("value")?,
    })
}

fn trace_span(mut fields: Fields) -> Result<TraceSpan, DecodeError> {
    Ok(TraceSpan {
        timestamp: fields.long("timestamp")?,
        cmdb_id: fields.string("cmdb_id")?,
        parent_id: fields.string("parent_id")?,
        span_id: fields.string("span_id")?,
        trace_id: fields.string("trace_id")?,
        duration: fields.long("duration")?,
    })
}

fn replay_start(mut fields: Fields) -> Result<ReplayStart, DecodeError> {
    Ok(ReplayStart {
        experiment_name: fields.string("experiment_name")?,
        experiment_config: fields.string("experiment_config")?,
        window_start_ms: fields.timestamp("window_start")?,
    })
}

fn replay_end(mut fields: Fields) -> Result<ReplayEnd, DecodeError> {
    let mut counts = Fields::of(fields.take("counts"), "counts")?;
    let mut count = |signal: Signal| {
        let value = counts.long(signal.name())?;
        u64::try_from(value).map_err(|_| DecodeError::NegativeCount {
            signal: signal.name(),
            value,
        })
    };
    Ok(ReplayEnd {
        counts: SignalCounts {
            metric_app: count(Signal::MetricApp)?,
            metric_container: count(Signal::MetricContainer)?,
            log_service: count(Signal::LogService)?,
            trace_span: count(Signal::TraceSpan)?,
        },
    })
}

/// The fields of a decoded record, taken by name.
struct Fields(Vec<(String, Value)>);

impl Fields {
    fn of(value: Value, field: &'static str) -> Result<Self, DecodeError> {
        match value {
            Value::Record(fields) => Ok(Self(fields)),
            other => Err(shape(field, "a record", &other)),
        }
    }

    /// The value of a field, or Null when the record has no such field.
    fn take(&mut self, name: &str) -> Value {
        self.0
            .iter_mut()
            .find(|(field, _)| field == name)
            .map_or(Value::Null, |(_, value)| {
                std::mem::replace(value, Value::Null)
            })
    }

    fn string(&mut self, name: &'static str) -> Result<String, DecodeError> {
        match self.take(name) {
            Value::String(text) => Ok(text),
            other => Err(shape(name, "a string", &other)),
        }
    }

    fn long(&mut self, name: &'static str) -> Result<i64, DecodeError> {
        match self.take(name) {
            Value::Long(number) => Ok(number),
            other => Err(shape(name, "a long", &other)),
        }
    }

    fn double(&mut self, name: &'static str) -> Result<f64, DecodeError> {
        match self.take(name) {
            Value::Double(number) => Ok(number),
            other => Err(shape(name, "a double", &other)),
        }
    }

    fn timestamp(&mut self, name: &'static str) -> Result<i64, DecodeError> {
        match self.take(name) {
            Value::TimestampMillis(ms) => Ok(ms),
            other => Err(shape(name, "a timestamp-millis", &other)),
        }
    }

    fn union(&mut self, name: &'static str) -> Result<(u32, Value), DecodeError> {
        match self.take(name) {
            Value::Union(branch, value) => Ok((branch, *value)),
            other => Err(shape(name, "a union", &other)),
        }
    }
}

fn shape(field: &'static str, expected: &'static str, found: &Value) -> DecodeError {
    // The variant name only: a value read from telemetry is data, not part of an error.
    let found = format!("{found:?}");
    let variant = found.split('(').next().unwrap_or_default().to_owned();
    DecodeError::Shape {
        field,
        expected,
        found: variant,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A span of `component` with these ids, in the formats of the dataset.
    fn span(component: &str, span_id: &str, parent_id: &str) -> TraceSpan {
        TraceSpan {
            timestamp: 1_614_996_000_011,
            cmdb_id: component.into(),
            parent_id: parent_id.into(),
            span_id: span_id.into(),
            trace_id: "gw0120210306095959238824".into(),
            duration: 24,
        }
    }

    /// (client, root, callee, server) of `span`.
    fn roles(span: &TraceSpan) -> (bool, bool, bool, bool) {
        (
            span.is_client(),
            span.is_root(),
            span.is_callee(),
            span.is_server(),
        )
    }

    const CLIENT_ID: &str = "369-bcou-st-c514cf3b-18730@2721";

    #[test]
    fn the_role_of_a_span_is_told_from_the_formats_of_its_ids() {
        let root = span("IG01", "21030600016288654739", "21030600016288654739");
        assert_eq!(roles(&root), (false, true, false, true), "IG root");
        let client = span("Tomcat04", CLIENT_ID, "21030600016288654732");
        assert_eq!(roles(&client), (true, false, false, false), "client span");
        let callee = span("MG02", "21030600016288623667", CLIENT_ID);
        assert_eq!(roles(&callee), (false, false, true, true), "callee's span");
        let internal = span("MG02", "21030600016288623668", "21030600016288623667");
        assert_eq!(roles(&internal), (false, false, false, false), "inner span");
    }

    #[test]
    fn a_number_is_ascii_digits_only_and_not_empty() {
        for id in ["", "2103060001628865473x", "-21030600", "２１"] {
            assert!(span("MG02", id, "21").is_client(), "{id:?}");
            assert!(span("MG02", "21", id).is_callee(), "{id:?}");
        }
    }

    #[test]
    fn a_client_span_of_its_own_parent_is_a_root_not_a_callee() {
        let looped = span("IG01", CLIENT_ID, CLIENT_ID);
        assert_eq!(roles(&looped), (true, true, false, true));
    }

    fn framed(schema_id: u32, body: &[u8]) -> Vec<u8> {
        let mut value = vec![MAGIC_BYTE];
        value.extend_from_slice(&schema_id.to_be_bytes());
        value.extend_from_slice(body);
        value
    }

    #[test]
    fn decode_without_value_is_an_error() {
        let decoder = Decoder::new().unwrap();
        assert!(matches!(decoder.decode(None), Err(DecodeError::Empty)));
    }

    #[test]
    fn decode_of_a_header_alone_is_a_framing_error() {
        let decoder = Decoder::new().unwrap();
        let error = decoder.decode(Some(&framed(7, &[]))).unwrap_err();
        assert!(matches!(
            error,
            DecodeError::Framing {
                len: 5,
                first: Some(0)
            }
        ));
    }

    #[test]
    fn decode_with_a_wrong_magic_byte_is_a_framing_error() {
        let decoder = Decoder::new().unwrap();
        let mut value = framed(7, &[2, 0]);
        value[0] = 1;
        let error = decoder.decode(Some(&value)).unwrap_err();
        assert!(matches!(
            error,
            DecodeError::Framing {
                len: 7,
                first: Some(1)
            }
        ));
    }

    #[test]
    fn decode_of_garbage_is_an_avro_error() {
        let decoder = Decoder::new().unwrap();
        // A string length of -1 (zigzag 0x01) cannot start a record.
        let error = decoder.decode(Some(&framed(7, &[0x01]))).unwrap_err();
        assert!(matches!(error, DecodeError::Avro(_)), "{error}");
    }

    #[test]
    fn split_frame_reads_the_schema_id_big_endian() {
        let value = framed(0x0102_0304, &[9]);
        assert_eq!(split_frame(&value).unwrap(), (0x0102_0304, &[9][..]));
    }

    #[test]
    fn schema_with_an_unknown_payload_record_is_refused() {
        let text = SCHEMA_TEXT.replacen("\"name\": \"TraceSpan\"", "\"name\": \"Unknown\"", 1);
        assert_ne!(text, SCHEMA_TEXT, "the replacement must apply");
        let error = Decoder::from_text(&text).err().unwrap();
        assert!(error.to_string().contains("unknown record"), "{error}");
    }

    #[test]
    fn schema_without_a_payload_union_is_refused() {
        let text =
            r#"{"type": "record", "name": "R", "fields": [{"name": "payload", "type": "long"}]}"#;
        let error = Decoder::from_text(text).err().unwrap();
        assert!(error.to_string().contains("no `payload` union"), "{error}");
    }

    #[test]
    fn schema_that_is_not_a_record_is_refused() {
        let error = Decoder::from_text(r#""long""#).err().unwrap();
        assert!(error.to_string().contains("not a record"), "{error}");
    }

    #[test]
    fn decoder_maps_every_union_branch_in_schema_order() {
        let decoder = Decoder::new().unwrap();
        assert_eq!(
            decoder.kinds,
            vec![
                Kind::Signal(Signal::MetricApp),
                Kind::Signal(Signal::MetricContainer),
                Kind::Signal(Signal::LogService),
                Kind::Signal(Signal::TraceSpan),
                Kind::Start,
                Kind::End,
            ]
        );
    }

    #[test]
    fn signal_counts_increment_and_total() {
        let mut counts = SignalCounts::default();
        for signal in Signal::ALL {
            counts.increment(signal);
        }
        counts.increment(Signal::TraceSpan);
        assert_eq!(
            counts,
            SignalCounts {
                metric_app: 1,
                metric_container: 1,
                log_service: 1,
                trace_span: 2
            }
        );
        assert_eq!(counts.total(), 5);
        assert_eq!(counts.get(Signal::LogService), 1);
    }

    #[test]
    fn shape_error_names_the_variant_not_the_value() {
        let error = shape("tc", "a string", &Value::Long(42));
        assert_eq!(error.to_string(), "field `tc` is Long: expected a string");
    }
}
