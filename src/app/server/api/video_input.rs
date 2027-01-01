//! One OpenAI video block. Leave decoding to the bounded generation worker.

use super::image_input;
use crate::app::media::video::{decode_upload, MAX_PACKET_BYTES};
use crate::ops::generation_runtime::VideoInput;
use base64::Engine as _;
use serde_json::{json, Value};
use std::{io::Read, net::IpAddr, time::Duration};

pub(super) fn take_url(body: &mut Value) -> Result<Option<String>, String> {
    let Some(turn) = body
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .and_then(|turns| turns.last_mut())
        .filter(|m| m["role"] == "user")
    else {
        return Ok(None);
    };
    let Some(parts) = turn["content"].as_array_mut() else {
        return Ok(None);
    };
    let mut video = None;
    for part in parts {
        if part["type"] != "video_url" {
            continue;
        }
        if video.is_some() {
            return Err("only one video is supported per request".into());
        }
        let Value::String(url) = part
            .get_mut("video_url")
            .and_then(|v| v.get_mut("url"))
            .map(Value::take)
            .ok_or("video_url requires a url")?
        else {
            return Err("video_url requires a string url".into());
        };
        video = Some(url);
        *part = json!({"type":"text", "text":"<|vision_start|><|video_pad|><|vision_end|>"});
    }
    Ok(video)
}

fn public_host(ip: IpAddr) -> bool {
    let ip = ip.to_canonical();
    if image_input::is_private_ip(ip) || ip.is_multicast() {
        return false;
    }
    match ip {
        IpAddr::V4(v4) => {
            !v4.is_documentation()
                && !matches!(
                    v4.octets(),
                    [0 | 240..=255, ..]
                        | [100, 64..=127, ..]
                        | [192, 0, 0, _]
                        | [192, 88, 99, _]
                        | [198, 18..=19, ..]
                )
        }
        // Require global unicast and exclude transition and documentation ranges.
        IpAddr::V6(v6) => {
            matches!(v6.segments()[0], 0x2000..=0x3fff)
                && !matches!(
                    v6.segments(),
                    [0x2001, 0..=0x1ff | 0xdb8, ..] | [0x2002 | 0x3fff, ..]
                )
        }
    }
}

fn fetch(url: &str) -> Result<Vec<u8>, String> {
    if !image_input::allow_remote() {
        return Err("remote video URLs require --allow-remote-images".into());
    }
    let url = reqwest::Url::parse(url).map_err(|_| "invalid video URL")?;
    if !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err("expected an HTTP(S) video URL without credentials".into());
    }
    let host = url.host_str().ok_or("missing video host")?;
    let addrs = url
        .socket_addrs(|| None)
        .map_err(|_| "cannot resolve video host")?;
    if addrs.is_empty() || !addrs.iter().all(|addr| public_host(addr.ip())) {
        return Err("video URL requires a public host".into());
    }
    // Pin the checked addresses and forbid redirects, including redirects to a local service.
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .resolve_to_addrs(host, &addrs)
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(15))
        .build()
        .map_err(|_| "could not create video client")?;
    let response = client
        .get(url)
        .send()
        .map_err(|_| "video download failed")?;
    if !response.status().is_success() {
        return Err(format!("video download returned {}", response.status()));
    }
    let mut bytes = Vec::new();
    response
        .take(MAX_PACKET_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "could not read video download")?;
    Ok(bytes)
}

pub(super) fn decode(url: &str) -> Result<VideoInput, String> {
    let bytes = if let Some(data) = url.strip_prefix("data:video/") {
        let (_, data) = data
            .split_once(";base64,")
            .ok_or("expected a base64 video data URL")?;
        if data.len() > MAX_PACKET_BYTES.div_ceil(3) * 4 {
            return Err("video exceeds upload limit".into());
        }
        base64::engine::general_purpose::STANDARD
            .decode(data)
            .map_err(|_| "invalid base64 video")?
    } else if url.starts_with("https://") || url.starts_with("http://") {
        fetch(url)?
    } else {
        return Err("expected data:video/...;base64,... or an HTTP(S) video URL".into());
    };
    decode_upload(&bytes, crate::app::media::video::Profile::WallBrain)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wall_brain_chat_video_preserves_order_and_checks_count() {
        let block = json!({"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}});
        let mut body = json!({"messages":[{"role":"user","content":[
            {"type":"text","text":"first"},block,{"type":"text","text":"last"}
        ]}]});
        assert_eq!(
            take_url(&mut body).unwrap().unwrap(),
            "data:video/mp4;base64,AAAA"
        );
        assert_eq!(
            body["messages"][0]["content"][1]["text"],
            "<|vision_start|><|video_pad|><|vision_end|>"
        );
        body["messages"][0]["content"] = json!([block, block]);
        assert!(take_url(&mut body).is_err());
        body["messages"][0]["content"] = json!([{"type":"video_url"}]);
        assert!(take_url(&mut body).is_err());
    }

    #[test]
    fn wall_brain_video_requires_public_destinations() {
        for addr in [
            "0.0.0.1",
            "127.0.0.1",
            "10.0.0.1",
            "100.64.0.1",
            "169.254.169.254",
            "198.19.0.1",
            "224.0.0.1",
            "::1",
            "::ffff:192.168.1.1",
            "64:ff9b::7f00:1",
            "2002:7f00:1::",
            "fc00::1",
            "fe80::1",
        ] {
            assert!(!public_host(addr.parse().unwrap()), "{addr}");
        }
        assert!(public_host("1.1.1.1".parse().unwrap()));
        assert!(public_host("2606:4700:4700::1111".parse().unwrap()));
    }

    #[test]
    fn wall_brain_rejects_bad_video_sources_before_decoding() {
        for url in [
            "file:///tmp/foo",
            "data:video/mp4;base64,+?",
            "data:video/mp4;base64,",
            "http://127.0.0.1/",
        ] {
            assert!(decode(url).is_err());
        }
    }
}
