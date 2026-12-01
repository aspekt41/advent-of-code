// =====================================================================
//  HYPER OPTIMIZED EXAMPLE WRITTEN BY CLAUDE OPUS 5.5
//
//  Not aspekt's solution. The original lives in src/main.rs.
//  Run from the src/ directory (so "input.txt" resolves):
//      cargo run --release --example claude_hyper
//  Correctness tests (all parsers must agree on tricky inputs):
//      cargo test --release --example claude_hyper
// =====================================================================
//
// Three interchangeable parsers feed the same counting array, so they
// can be benchmarked against each other:
//
//   scalar  one byte at a time (the previous version of this file)
//   swar    "SIMD within a register": 8 bytes = 2 records per u64
//   neon    ARM NEON SIMD: 32 bytes = 8 records per iteration
//
// The SIMD tricks rely on the input's shape: every line is 3 digits
// plus '\n', so each record is exactly 4 bytes. The fast paths CHECK
// that shape for every chunk; any chunk that doesn't match (short
// numbers, CRLF, blank lines, the tail of the file) is handled one
// line at a time by the scalar parser, after which the fast path
// resumes. So odd input is still correct, just slower.
//
// After counting, one pass over the array keeps a running top-3 and
// bottom-3 (no sort). Each candidate is packed into one u32 key
// (count << 16 | number), so "by count, then by number" is a single
// integer compare and ties resolve deterministically.

use std::fs;
use std::hint::black_box;
use std::time::{Duration, Instant};

const FILE_NAME: &str = "input.txt";
const RUNS: u32 = 10_000;
const ROUNDS: u32 = 5; // each benchmark is repeated; the best round is reported
const SLOTS: usize = 1024;
const MASK: usize = SLOTS - 1; // `n & MASK` lets the compiler drop bounds checks

type Counts = [u16; SLOTS];
/// (top 3 numbers, part 1 product, bottom 3 numbers, part 2 product)
type Answer = ([u64; 3], u64, [u64; 3], u64);

// ---------------------------------------------------------------------
// Scalar: parse one line starting at `i`, count it, return the index
// just past its '\n'. Every fast path falls back to this.
// ---------------------------------------------------------------------
#[inline(always)]
fn scalar_line(input: &[u8], mut i: usize, counts: &mut Counts) -> usize {
    let mut n = 0usize;
    let mut any_digit = false;
    while i < input.len() {
        let b = input[i];
        i += 1;
        if b == b'\n' {
            break;
        }
        if b.is_ascii_digit() {
            n = n * 10 + (b - b'0') as usize;
            any_digit = true;
        }
        // anything else (e.g. '\r') is ignored
    }
    if any_digit {
        counts[n] += 1; // bounds-checked: panics on numbers >= 1024
    }
    i
}

fn count_scalar(input: &[u8], counts: &mut Counts) {
    let mut i = 0;
    while i < input.len() {
        i = scalar_line(input, i, counts);
    }
}

// ---------------------------------------------------------------------
// SWAR: load 8 bytes as one little-endian u64. If the input is two
// "ddd\n" records, subtracting 0x0A303030_0A303030 turns every digit
// byte into 0..=9 and every '\n' byte into 0, with no borrows.
// ---------------------------------------------------------------------
fn count_swar(input: &[u8], counts: &mut Counts) {
    const SUB: u64 = 0x0A30_3030_0A30_3030; // per record: '0','0','0','\n'
    const HIGH: u64 = 0x8080_8080_8080_8080;
    const NL_BYTES: u64 = 0xFF00_0000_FF00_0000;

    let len = input.len();
    let mut i = 0;
    while i < len {
        if i + 8 <= len {
            let w = u64::from_le_bytes(input[i..i + 8].try_into().unwrap());
            let d = w.wrapping_sub(SUB);
            // A byte that was too small underflows to >= 0x80; a byte that is
            // >= 10 after subtracting reaches >= 0x80 once we add 0x76.
            // Newline positions must be exactly 0.
            let valid = (d | d.wrapping_add(0x7676_7676_7676_7676)) & HIGH == 0
                && d & NL_BYTES == 0;
            if valid {
                let n0 = (d & 0xFF) * 100 + ((d >> 8) & 0xFF) * 10 + ((d >> 16) & 0xFF);
                let n1 = ((d >> 32) & 0xFF) * 100 + ((d >> 40) & 0xFF) * 10 + ((d >> 48) & 0xFF);
                counts[n0 as usize & MASK] += 1;
                counts[n1 as usize & MASK] += 1;
                i += 8;
                continue;
            }
        }
        i = scalar_line(input, i, counts);
    }
}

// ---------------------------------------------------------------------
// NEON (aarch64 / Apple Silicon): two 16-byte vectors = 8 records.
//
//   bytes:      '6' '1' '7' '\n' '5' '5' '1' '\n' ...
//   - '0':       6   1   7  218   5   5   1  218  ...   (218 = '\n'-'0' wrapped)
//   × weights: 100  10   1    0 100  10   1    0  ...   (widened to u16)
//   pairwise add  -> 600+10, 7+0, 500+50, 1+0, ...
//   pairwise add  -> 617, 551, ...                       (8 numbers in one u16x8)
// ---------------------------------------------------------------------
#[cfg(target_arch = "aarch64")]
fn count_neon(input: &[u8], counts: &mut Counts) {
    use std::arch::aarch64::*;

    const NL_PATTERN: [u8; 16] = [0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF];
    const WEIGHTS: [u8; 16] = [100, 10, 1, 0, 100, 10, 1, 0, 100, 10, 1, 0, 100, 10, 1, 0];

    let len = input.len();
    let ptr = input.as_ptr();
    let mut i = 0;
    let mut nums = [0u16; 8];

    // SAFETY: NEON is always present on aarch64, and every load reads
    // 32 bytes at `ptr + i` only after checking `i + 32 <= len`.
    unsafe {
        let ascii_zero = vdupq_n_u8(b'0');
        let ascii_nl = vdupq_n_u8(b'\n');
        let ten = vdupq_n_u8(10);
        let expect_nl = vld1q_u8(NL_PATTERN.as_ptr());
        let weights = vld1q_u8(WEIGHTS.as_ptr());

        while i < len {
            if i + 32 <= len {
                let va = vld1q_u8(ptr.add(i));
                let vb = vld1q_u8(ptr.add(i + 16));
                let da = vsubq_u8(va, ascii_zero);
                let db = vsubq_u8(vb, ascii_zero);

                // Valid iff: digit exactly where expect_nl is 0, and
                // '\n' exactly where expect_nl is 0xFF.
                let ok_a = vandq_u8(
                    veorq_u8(vcltq_u8(da, ten), expect_nl),
                    vceqq_u8(vceqq_u8(va, ascii_nl), expect_nl),
                );
                let ok_b = vandq_u8(
                    veorq_u8(vcltq_u8(db, ten), expect_nl),
                    vceqq_u8(vceqq_u8(vb, ascii_nl), expect_nl),
                );

                if vminvq_u8(vandq_u8(ok_a, ok_b)) == 0xFF {
                    let pa = vpaddq_u16(
                        vmull_u8(vget_low_u8(da), vget_low_u8(weights)),
                        vmull_high_u8(da, weights),
                    );
                    let pb = vpaddq_u16(
                        vmull_u8(vget_low_u8(db), vget_low_u8(weights)),
                        vmull_high_u8(db, weights),
                    );
                    vst1q_u16(nums.as_mut_ptr(), vpaddq_u16(pa, pb));

                    // Histogram updates have no SIMD equivalent; 8 scalar increments.
                    for &n in &nums {
                        counts[n as usize & MASK] += 1;
                    }
                    i += 32;
                    continue;
                }
            }
            i = scalar_line(input, i, counts);
        }
    }
}

// Non-ARM machines (e.g. x86) get the portable SWAR parser instead.
#[cfg(not(target_arch = "aarch64"))]
fn count_neon(input: &[u8], counts: &mut Counts) {
    count_swar(input, counts)
}

// ---------------------------------------------------------------------
// Select top 3 / bottom 3 by (count, number) in one pass, no sort.
// ---------------------------------------------------------------------
#[inline(always)]
fn key(count: u16, number: usize) -> u32 {
    ((count as u32) << 16) | number as u32
}

fn select(counts: &Counts) -> Answer {
    // top[0] >= top[1] >= top[2];  bot[0] <= bot[1] <= bot[2]
    let mut top = [0u32; 3];
    let mut bot = [u32::MAX; 3];
    for (number, &c) in counts.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let k = key(c, number);

        if k > top[2] {
            if k > top[1] {
                top[2] = top[1];
                if k > top[0] {
                    top[1] = top[0];
                    top[0] = k;
                } else {
                    top[1] = k;
                }
            } else {
                top[2] = k;
            }
        }

        if k < bot[2] {
            if k < bot[1] {
                bot[2] = bot[1];
                if k < bot[0] {
                    bot[1] = bot[0];
                    bot[0] = k;
                } else {
                    bot[1] = k;
                }
            } else {
                bot[2] = k;
            }
        }
    }

    let num = |k: u32| (k & 0xFFFF) as u64;
    let t = [num(top[0]), num(top[1]), num(top[2])];
    let b = [num(bot[0]), num(bot[1]), num(bot[2])];
    (t, t[0] * t[1] * t[2], b, b[0] * b[1] * b[2])
}

fn solve_with(input: &[u8], count: fn(&[u8], &mut Counts)) -> Answer {
    let mut counts = [0u16; SLOTS];
    count(input, &mut counts);
    select(&counts)
}

// ---------------------------------------------------------------------
// Benchmark harness: best average over ROUNDS rounds of RUNS calls.
// ---------------------------------------------------------------------
fn bench<T>(name: &str, mut f: impl FnMut() -> T) -> Duration {
    let mut best = Duration::MAX;
    for _ in 0..ROUNDS {
        let start = Instant::now();
        for _ in 0..RUNS {
            black_box(f());
        }
        best = best.min(start.elapsed() / RUNS);
    }
    println!("  {name:<28} {best:>10.3?} per run");
    best
}

fn main() {
    println!("*** HYPER OPTIMIZED EXAMPLE WRITTEN BY CLAUDE OPUS 5.5 ***");

    let input = fs::read(FILE_NAME).expect("failed to read file");

    let (t, p1, b, p2) = solve_with(&input, count_neon);
    println!(
        "The part one final answer is that {} * {} * {} equals {}",
        t[0], t[1], t[2], p1
    );
    println!(
        "The part two final answer is that {} * {} * {} equals {}",
        b[0], b[1], b[2], p2
    );

    // All parsers must agree before we bother timing them.
    assert_eq!(solve_with(&input, count_scalar), (t, p1, b, p2), "scalar disagrees");
    assert_eq!(solve_with(&input, count_swar), (t, p1, b, p2), "swar disagrees");

    println!(
        "\nBenchmarks ({} bytes, best of {ROUNDS} rounds x {RUNS} runs):",
        input.len()
    );
    let scalar = bench("full solve, scalar", || {
        solve_with(black_box(&input), count_scalar)
    });
    let swar = bench("full solve, swar", || {
        solve_with(black_box(&input), count_swar)
    });
    let neon = bench("full solve, neon", || {
        solve_with(black_box(&input), count_neon)
    });

    println!("  -- breakdown of the neon solve --");
    bench("  counting only (neon)", || {
        let mut counts = [0u16; SLOTS];
        count_neon(black_box(&input), &mut counts);
        counts
    });
    let mut counts = [0u16; SLOTS];
    count_neon(&input, &mut counts);
    bench("  select top/bottom 3 only", || select(black_box(&counts)));

    println!(
        "\n  speedup vs scalar: swar {:.1}x, neon {:.1}x",
        scalar.as_secs_f64() / swar.as_secs_f64(),
        scalar.as_secs_f64() / neon.as_secs_f64()
    );
}

// ---------------------------------------------------------------------
// Tests: SWAR and NEON must produce exactly the same counts as the
// plain scalar parser on inputs designed to trip the fast paths.
// ---------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;

    fn counts_of(input: &[u8], f: fn(&[u8], &mut Counts)) -> Vec<u16> {
        let mut c = [0u16; SLOTS];
        f(input, &mut c);
        c.to_vec()
    }

    fn check(input: &[u8]) {
        let want = counts_of(input, count_scalar);
        assert_eq!(counts_of(input, count_swar), want, "swar mismatch");
        assert_eq!(counts_of(input, count_neon), want, "neon mismatch");
    }

    /// Tiny deterministic PRNG so the tests need no dependencies.
    fn lcg(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *state >> 33
    }

    #[test]
    fn real_input() {
        check(&fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/src/input.txt")).unwrap());
    }

    #[test]
    fn edge_cases() {
        check(b"");
        check(b"123");
        check(b"123\n");
        check(b"5\n17\n123\n999\n100\n");
        check(b"123\r\n456\r\n789\r\n");
        check(b"123\n\n456\n\n\n789\n");
        check(b"100\n200\n300\n400\n500\n600\n700\n800\n9\n100\n200\n300\n400\n500\n600\n700\n800\n");
    }

    #[test]
    fn random_mixed_widths() {
        let mut s = 42u64;
        for _ in 0..200 {
            let mut input = Vec::new();
            for _ in 0..(lcg(&mut s) % 300) {
                // mostly 3-digit, sometimes 1-2 digits, sometimes CRLF or blank lines
                let n = match lcg(&mut s) % 10 {
                    0 => lcg(&mut s) % 10,
                    1 => lcg(&mut s) % 100,
                    _ => 100 + lcg(&mut s) % 900,
                };
                input.extend_from_slice(n.to_string().as_bytes());
                match lcg(&mut s) % 20 {
                    0 => input.extend_from_slice(b"\r\n"),
                    1 => input.extend_from_slice(b"\n\n"),
                    _ => input.push(b'\n'),
                }
            }
            if lcg(&mut s) % 2 == 0 {
                input.pop(); // sometimes no trailing newline
            }
            check(&input);
        }
    }
}
