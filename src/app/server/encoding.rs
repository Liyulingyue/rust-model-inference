//! Shared payload decoding for the HTTP endpoints.
//!
//! `base64_decode` and `decode_data_url` are the two shapes every endpoint
//! that takes an inline payload needs; they lived inline in `api.rs` and
//! `api/image_input.rs` before, with slightly different whitespace handling.
//! The versions here are the union of the behaviours:
//!
//! * ASCII whitespace inside the payload is skipped (SDKs wrap long base64
//!   strings across lines),
//! * padded and unpadded standard base64 are both accepted,
//! * `data:<mime>;base64,<payload>` URLs are split with the comma checked,
//!   and a `http(s)://` prefix is rejected up front — an inference server
//!   does not fetch caller-supplied URLs (see `api/image_input.rs` for the
//!   opt-in remote path).
//!
//! `what` keeps the caller's noun in the error message ("image", "voice",
//! "page"), so each endpoint's errors still read like its own.

use base64::Engine as _;

/// Decodes standard base64, padded or not, skipping ASCII whitespace.
pub(super) fn base64_decode(payload: &str) -> Result<Vec<u8>, String> {
    let cleaned: Vec<u8> = payload
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    base64::engine::general_purpose::STANDARD
        .decode(&cleaned)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(&cleaned))
        .map_err(|e| format!("invalid base64: {e}"))
}

/// One decoded inline payload, with the mime type from its data URL.
#[derive(Debug)]
pub(super) struct DataUrl {
    pub bytes: Vec<u8>,
    /// The `<mime>` of `data:<mime>;base64,<payload>`, when it was given.
    pub mime: Option<String>,
}

/// Decodes a `data:<mime>;base64,<payload>` URL, or bare base64.
pub(super) fn decode_data_url(source: &str) -> Result<DataUrl, String> {
    if source.starts_with("http://") || source.starts_with("https://") {
        return Err(
            "remote URLs are not supported; send a base64 data URL (data:<mime>;base64,...)".into(),
        );
    }
    match source.strip_prefix("data:") {
        Some(rest) => {
            let (header, body) = rest
                .split_once(',')
                .ok_or("malformed data URL: missing comma")?;
            if !header.contains(";base64") {
                return Err(
                    "only base64 data URLs are supported (data:<mime>;base64,<data>)".into(),
                );
            }
            let mime = header.split(';').next().map(str::to_owned);
            Ok(DataUrl {
                bytes: base64_decode(body)?,
                mime,
            })
        }
        None => Ok(DataUrl {
            bytes: base64_decode(source)?,
            mime: None,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_accepts_padding_unpadded_and_wrapped_lines() {
        for input in ["TQ==", "TQ", " TQ==\n", "TQ\n=="] {
            assert_eq!(base64_decode(input).unwrap(), b"M", "{input}");
        }
        for input in ["T", "TQ=garbage", "@@@"] {
            assert!(base64_decode(input).is_err(), "{input}");
        }
    }

    #[test]
    fn data_url_splitting_checks_the_comma_and_the_base64_marker() {
        let decoded = decode_data_url("data:image/png;base64,TQ==").unwrap();
        assert_eq!(decoded.bytes, b"M");
        assert_eq!(decoded.mime.as_deref(), Some("image/png"));
        assert!(decode_data_url("data:image/png,TQ==").is_err());
        assert!(decode_data_url("data:;base64").is_err());
        assert_eq!(
            decode_data_url("data:image/png;base64, TQ==")
                .unwrap()
                .bytes,
            b"M"
        );
    }

    #[test]
    fn bare_base64_and_remote_urls() {
        assert_eq!(decode_data_url("TQ==").unwrap().bytes, b"M");
        let error = decode_data_url("https://example.com/page.png").unwrap_err();
        assert!(error.contains("remote URLs"), "{error}");
    }
}
