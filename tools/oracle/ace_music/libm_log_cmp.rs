// Does `host_libm.glsl`'s `libm_log` (the x87 80-bit flavour) agree with the
// host's `logf` bit for bit, and does `nemotron_h_ssm_libm.glsl`'s
// `glibc_logf` (glibc's own algorithm, transcribed) agree?
//
// The device path picks its logarithm through `log_reference`, and the CPU
// path calls the host's `logf`, so the two must agree on the values the
// softplus sees. This program ports both GLSL implementations to Rust -- the
// `host_libm.glsl` one keeps its f32 double-double arithmetic, the Nemotron-H
// one keeps its f64 arithmetic -- and compares them with `f32::ln` (glibc's
// `logf`).
//
// Usage: libm_log_cmp <host_libm.glsl> <nemotron_h_ssm_libm.glsl>

fn pairs(source: &str, name: &str) -> Vec<(f32, f32)> {
    let start = source
        .find(&format!("const vec2 {name}"))
        .unwrap_or_else(|| panic!("no table {name}"));
    let open = source[start..].find("vec2[16](").unwrap() + start + "vec2[16](".len();
    let body_end = source[open..].find("\n);").unwrap() + open;
    let body = &source[open..body_end];
    let mut out = Vec::new();
    let mut rest = body;
    while let Some(at) = rest.find("vec2(") {
        let entry = &rest[at + "vec2(".len()..];
        let close = entry.find(')').unwrap();
        let inner = &entry[..close];
        let mut parts = inner.split(',');
        let hi = parts.next().unwrap().trim().parse::<f32>().unwrap();
        let lo = parts.next().unwrap().trim().parse::<f32>().unwrap();
        out.push((hi, lo));
        rest = &entry[close..];
    }
    out
}

fn doubles(source: &str, name: &str) -> Vec<f64> {
    let start = source
        .find(&format!("const double {name}"))
        .unwrap_or_else(|| panic!("no table {name}"));
    let open = source[start..].find("double[16](").unwrap() + start + "double[16](".len();
    let body_end = source[open..].find("\n);").unwrap() + open;
    source[open..body_end]
        .split(',')
        .filter_map(|piece| {
            let piece = piece.trim().trim_end_matches("lf").trim();
            if piece.is_empty() {
                None
            } else {
                Some(piece.parse::<f64>().unwrap())
            }
        })
        .collect()
}

/// `host_libm.glsl`'s `libm_add`, in f32 with `precise` semantics: every
/// step is one IEEE operation, so no multiply-add contraction happens.
fn libm_add(a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
    let s = a.0 + b.0;
    let v = s - a.0;
    let e = (a.0 - (s - v)) + (b.0 - v) + a.1 + b.1;
    let h = s + e;
    (h, e - (h - s))
}

fn libm_mul(a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
    let p = a.0 * b.0;
    let ah = f32::from_bits(a.0.to_bits() & 0xfffff000);
    let bh = f32::from_bits(b.0.to_bits() & 0xfffff000);
    let al = a.0 - ah;
    let bl = b.0 - bh;
    let e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    let mut e = e + (a.0 * b.1 + a.1 * b.0);
    let h = p + e;
    (h, e - (h - p))
}

/// `host_libm.glsl`'s `libm_log`: the x87 80-bit logarithm, rounded to f32.
fn libm_log(x: f32, invc: &[(f32, f32)], c: &[(f32, f32)]) -> f32 {
    if x <= 0.0 || x.is_infinite() || x.is_nan() || x < f32::from_bits(0x00800000) {
        return x.ln();
    }
    let ix = x.to_bits();
    let tmp = ix - 0x3f330000;
    let i = ((tmp >> 19) & 15) as usize;
    let k = (tmp as i32) >> 23;
    let z = f32::from_bits(ix - (tmp & 0xff800000));
    let r = libm_mul((z, 0.0), invc[i]);
    let r = libm_add(r, (-1.0, 0.0));
    let y0 = libm_add(c[i], libm_mul((k as f32, 0.0), (0.6931471824645996, -1.9046542121259336e-09)));
    let r2 = libm_mul(r, r);
    let mut y = libm_add(
        libm_mul((0.33345675468444824, 1.1059618110209612e-08), r),
        (-0.4999997615814209, 1.3001210774632455e-08),
    );
    y = libm_add(libm_mul((-0.25089341402053833, -8.121832983931654e-09), r2), y);
    y = libm_add(libm_mul(y, r2), libm_add(y0, r));
    y.0 + y.1
}

/// `nemotron_h_ssm_libm.glsl`'s `glibc_logf`: glibc's own algorithm, in f64.
fn glibc_logf(x: f32, invc: &[f64], logc: &[f64]) -> f32 {
    let mut ix = x.to_bits();
    if ix == 0x3f800000 {
        return 0.0;
    }
    if ix.wrapping_sub(0x00800000) >= 0x7f800000u32.wrapping_sub(0x00800000) {
        if ix.wrapping_mul(2) == 0 {
            return f32::NEG_INFINITY;
        }
        if ix == 0x7f800000 {
            return x;
        }
        if ix & 0x80000000 != 0 || ix.wrapping_mul(2) >= 0xff000000 {
            return f32::NAN;
        }
        ix = (f32::from_bits(ix) * 8388608.0).to_bits();
        ix -= 23 << 23;
    }
    let tmp = ix - 0x3f330000;
    let i = ((tmp >> 19) % 16) as usize;
    let k = (tmp as i32) >> 23;
    let iz = ix - (tmp & 0xff800000);
    let z = f32::from_bits(iz) as f64;
    let r = z * invc[i] - 1.0;
    let y0 = logc[i] + (k as f64) * 0.69314718055994529;
    let r2 = r * r;
    let mut y = 0.33345676574406602 * r + -0.49999974858021029;
    y = -0.25089342214237154 * r2 + y;
    y = y * r2 + (y0 + r);
    y as f32
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let host = std::fs::read_to_string(&args[1]).expect("host_libm.glsl");
    let nemotron = std::fs::read_to_string(&args[2]).expect("nemotron_h_ssm_libm.glsl");

    let invc_pairs = pairs(&host, "libm_log_invc");
    let c_pairs = pairs(&host, "libm_log_c");
    let glibc_invc = doubles(&nemotron, "LOGF_INVC");
    let glibc_logc = doubles(&nemotron, "LOGF_LOGC");

    // The softplus sees `log(1 + exp(z))`, so the interesting inputs are
    // `1 + exp(z)` for the range the SSM decay uses.
    let mut compared = 0u64;
    let mut arm_diff = 0u64;
    let mut glibc_diff = 0u64;
    let mut worst_arm = 0u64;
    let mut worst_glibc = 0u64;
    let mut samples: Vec<(f32, f32, f32)> = Vec::new();

    let mut z = -40.0f32;
    while z < 20.0 {
        let argument = 1.0 + z.exp();
        if argument.is_finite() && argument > 0.0 {
            let host_value = argument.ln();
            let arm_value = libm_log(argument, &invc_pairs, &c_pairs);
            let glibc_value = glibc_logf(argument, &glibc_invc, &glibc_logc);
            compared += 1;
            let arm_delta = (arm_value.to_bits() as i64 - host_value.to_bits() as i64).unsigned_abs();
            let glibc_delta =
                (glibc_value.to_bits() as i64 - host_value.to_bits() as i64).unsigned_abs();
            if arm_delta != 0 {
                arm_diff += 1;
                worst_arm = worst_arm.max(arm_delta);
                if samples.len() < 6 {
                    samples.push((argument, host_value, arm_value));
                }
            }
            if glibc_delta != 0 {
                glibc_diff += 1;
                worst_glibc = worst_glibc.max(glibc_delta);
            }
        }
        z += 0.0001;
    }

    println!("softplus arguments compared: {compared}");
    println!(
        "host_libm.glsl libm_log vs glibc logf: {arm_diff} differ (worst {worst_arm} ulp)"
    );
    println!(
        "nemotron glibc_logf vs glibc logf:       {glibc_diff} differ (worst {worst_glibc} ulp)"
    );
    for (argument, host_value, arm_value) in samples {
        println!(
            "  1+exp(z)={argument:.9} host={host_value:.9e} ({:#010x}) libm_log={arm_value:.9e} ({:#010x})",
            host_value.to_bits(),
            arm_value.to_bits()
        );
    }

    // A second pass: the raw logarithm over a wide range of arguments.
    let mut compared = 0u64;
    let mut arm_diff = 0u64;
    let mut glibc_diff = 0u64;
    let mut bits = 0x3f000000u32; // 0.5
    while bits < 0x41800000 {
        let value = f32::from_bits(bits);
        let host_value = value.ln();
        let arm_value = libm_log(value, &invc_pairs, &c_pairs);
        let glibc_value = glibc_logf(value, &glibc_invc, &glibc_logc);
        compared += 1;
        if arm_value.to_bits() != host_value.to_bits() {
            arm_diff += 1;
        }
        if glibc_value.to_bits() != host_value.to_bits() {
            glibc_diff += 1;
        }
        bits = bits.wrapping_add(1);
    }
    println!("raw arguments in [0.5, 2^24) compared: {compared}");
    println!("  libm_log differs on {arm_diff}, glibc_logf differs on {glibc_diff}");
    // Print the first few disagreements.
    let mut shown = 0;
    let mut bits = 0x3f000000u32;
    while bits < 0x41800000 && shown < 6 {
        let value = f32::from_bits(bits);
        let host_value = value.ln();
        let arm_value = libm_log(value, &invc_pairs, &c_pairs);
        let glibc_value = glibc_logf(value, &glibc_invc, &glibc_logc);
        if arm_value.to_bits() != host_value.to_bits() {
            println!(
                "  libm_log differs at {value:.9e}: host {host_value:.9e} ({:#010x}) vs {arm_value:.9e} ({:#010x})",
                host_value.to_bits(), arm_value.to_bits()
            );
            shown += 1;
        } else if glibc_value.to_bits() != host_value.to_bits() {
            println!(
                "  glibc_logf differs at {value:.9e}: host {host_value:.9e} ({:#010x}) vs {glibc_value:.9e} ({:#010x})",
                host_value.to_bits(), glibc_value.to_bits()
            );
            shown += 1;
        }
        bits = bits.wrapping_add(1);
    }
}
