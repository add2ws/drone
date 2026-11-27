use futures::stream::{self, BoxStream, StreamExt};
use drone_core::LlmError;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

/// Parses a `reqwest::Response` byte stream into SSE events, honoring `cancel`.
pub fn parse_sse_stream(
    resp: reqwest::Response,
    cancel: CancellationToken,
) -> BoxStream<'static, Result<SseEvent, LlmError>> {
    let byte_stream = resp.bytes_stream();
    let s = stream::unfold(
        (
            byte_stream,
            Vec::<u8>::new(),
            Option::<String>::None,
            Vec::<String>::new(),
            cancel,
            false,
        ),
        |(mut byte_stream, mut buf, mut cur_event, mut cur_data, cancel, mut eof)| async move {
            loop {
                // First try extracting a complete line from buf.
                if let Some(nl_pos) = buf.iter().position(|&b| b == b'\n') {
                    let mut line_bytes = buf.drain(..=nl_pos).collect::<Vec<u8>>();
                    // Strip trailing \n and optional \r
                    if line_bytes.last() == Some(&b'\n') {
                        line_bytes.pop();
                    }
                    if line_bytes.last() == Some(&b'\r') {
                        line_bytes.pop();
                    }
                    let line = String::from_utf8_lossy(&line_bytes).into_owned();

                    if line.is_empty() {
                        if !cur_data.is_empty() {
                            let ev = SseEvent {
                                event: cur_event.take(),
                                data: cur_data.join("\n"),
                            };
                            cur_data.clear();
                            return Some((
                                Ok(ev),
                                (byte_stream, buf, cur_event, cur_data, cancel, eof),
                            ));
                        }
                        cur_event = None;
                        continue;
                    }

                    if line.starts_with(':') {
                        continue;
                    }

                    let (field, val) = match line.split_once(':') {
                        Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
                        None => (line.as_str(), ""),
                    };

                    match field {
                        "event" => cur_event = Some(val.to_owned()),
                        "data" => cur_data.push(val.to_owned()),
                        _ => {}
                    }
                    continue;
                }

                if eof {
                    // Flush trailing buffered line/event if any.
                    if !buf.is_empty() {
                        let line = String::from_utf8_lossy(&buf).trim_end_matches('\r').to_owned();
                        buf.clear();
                        if let Some((f, v)) = line.split_once(':') {
                            let v = v.strip_prefix(' ').unwrap_or(v);
                            if f == "data" {
                                cur_data.push(v.to_owned());
                            }
                        }
                    }
                    if !cur_data.is_empty() {
                        let ev = SseEvent {
                            event: cur_event.take(),
                            data: cur_data.join("\n"),
                        };
                        cur_data.clear();
                        return Some((
                            Ok(ev),
                            (byte_stream, buf, cur_event, cur_data, cancel, eof),
                        ));
                    }
                    return None;
                }

                let next = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => {
                        return Some((
                            Err(LlmError::Cancelled),
                            (byte_stream, buf, cur_event, cur_data, cancel, true),
                        ));
                    }
                    chunk = byte_stream.next() => chunk,
                };

                match next {
                    Some(Ok(bytes)) => buf.extend_from_slice(&bytes),
                    Some(Err(err)) => {
                        return Some((
                            Err(LlmError::Http(crate::format_error_chain(&err))),
                            (byte_stream, buf, cur_event, cur_data, cancel, true),
                        ));
                    }
                    None => {
                        eof = true;
                    }
                }
            }
        },
    );

    Box::pin(s)
}
