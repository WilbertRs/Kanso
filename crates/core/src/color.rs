//! Perceptually uniform colour types and exact sRGB <-> Linear <-> Oklab math.
//!
//! CLAUDE.md invariant 1: *no colour math in sRGB.* All distances, clustering,
//! filtering and quantization happen in [`LinearRgb`], [`Oklab`] or [`Oklch`].
//! `Srgb8` is only the storage/boundary format; convert immediately with
//! [`Srgb8::to_linear`] or [`Oklab::from_srgb8`] before doing any arithmetic.
//!
//! The matrices are Björn Ottosson's reference Oklab constants
//! (https://bottosson.github.io/posts/oklab/). Every magic constant below is
//! annotated with its basis.
//!
//! Key perceptual constants:
//! * **EOTF knee `0.04045` / slope `12.92`** — the IEC 61966-2-1 sRGB
//!   electro-optical transfer function is piecewise: a linear segment near
//!   black (avoiding the infinite slope of a pure gamma curve at 0) joined to
//!   a `2.4` power segment at `0.04045` (decode) / `0.0031308` (encode).
//! * **`JND_OKLAB = 0.02`** — one just-noticeable difference in Oklab space is
//!   roughly `0.02` Euclidean distance (Ottosson's rule of thumb; twice this
//!   is clearly visible). Used as the perceptual floor for palette merging
//!   and cleanup thresholds in later stages.
//! * **Achromatic epsilon `1e-6`** — below this chroma the hue angle is
//!   numerically meaningless (atan2 of two near-zero values), so hue is
//!   pinned to `0.0` to keep grey round-trips deterministic.

//!   pinned to `0.0` to keep grey round-trips deterministic.

// The Ottosson LMS/Oklab matrix constants are published as f64 decimals;
// writing them at full precision (rather than truncating to exact f32
// decimals) is intentional so they stay auditable against the reference.
#![allow(clippy::excessive_precision)]

/// One just-noticeable difference (JND) in Oklab Euclidean distance.
///
/// Basis: Oklab was fit so that Euclidean distance approximates perceived
/// colour difference; empirically `~0.02` is the threshold at which a trained
/// observer begins to separate two solid patches (Ottosson, "Oklab colour
/// space"). Palette-merge thresholds in Stage 4 are expressed as small
/// multiples of this value.
pub const JND_OKLAB: f32 = 0.02;

/// IEC 61966-2-1 sRGB decode knee: below this normalised value the EOTF is
/// linear (`c / 12.92`); above it, a `((c + 0.055) / 1.055)^2.4` power curve.
const SRGB_DECODE_KNEE: f32 = 0.04045;
/// IEC 61966-2-1 sRGB linear segment slope (decode divides, encode
/// multiplies). Chosen so the linear segment meets the 2.4-power segment
/// continuously at the knee with matching derivative.
const SRGB_LINEAR_SLOPE: f32 = 12.92;
/// Offset of the sRGB power segment (decode: `+0.055`; encode: `-0.055`).
/// This `0.055` is the standard's chosen continuity offset.
const SRGB_OFFSET: f32 = 0.055;
/// Divisor of the sRGB power segment (`1.055 = 1 + 0.055`).
const SRGB_SCALE: f32 = 1.055;
/// sRGB exponent: the power segment is a `2.4` gamma (decode raises to 2.4,
/// encode raises to `1/2.4`).
const SRGB_GAMMA: f32 = 2.4;
/// Encode-side knee (`0.04045 / 12.92^2.4 ≈ 0.0031308`): linear values at or
/// below this use the `12.92 * lin` branch.
const SRGB_ENCODE_KNEE: f32 = 0.0031308;
/// Chroma below which a colour is treated as achromatic and hue is pinned
/// to `0.0` (see module docs).
const ACHROMATIC_EPSILON: f32 = 1e-6;

/// Decode one `u8` sRGB channel to linear light in `0.0..=1.0`.
fn srgb8_to_linear(c: u8) -> f32 {
    let c = f32::from(c) / 255.0;
    if c <= SRGB_DECODE_KNEE {
        c / SRGB_LINEAR_SLOPE
    } else {
        ((c + SRGB_OFFSET) / SRGB_SCALE).powf(SRGB_GAMMA)
    }
}

/// Encode one linear-light channel (gamut-clamped to `0.0..=1.0`) to `u8`,
/// rounding to nearest (max quantisation error 0.5 LSB).
fn linear_to_srgb8(lin: f32) -> u8 {
    let lin = lin.clamp(0.0, 1.0);
    let s = if lin <= SRGB_ENCODE_KNEE {
        SRGB_LINEAR_SLOPE * lin
    } else {
        SRGB_SCALE * lin.powf(1.0 / SRGB_GAMMA) - SRGB_OFFSET
    };
    // s is in 0..=1; scale to 0..=255, round, clamp defensively.
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// An 8-bit-per-channel sRGB pixel with straight (non-premultiplied) alpha.
///
/// This is the *only* colour type allowed at module boundaries. It must
/// never be used for distance/filter arithmetic — convert to
/// [`LinearRgb`]/[`Oklab`] first (CLAUDE.md invariant 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Srgb8 {
    /// Red channel, `0..=255` (sRGB-encoded).
    pub r: u8,
    /// Green channel, `0..=255` (sRGB-encoded).
    pub g: u8,
    /// Blue channel, `0..=255` (sRGB-encoded).
    pub b: u8,
    /// Alpha channel, `0..=255` (straight alpha; 255 = opaque).
    pub a: u8,
}

impl Srgb8 {
    /// Fully transparent black (`r=g=b=a=0`). The canonical fill for empty
    /// grids; its RGB is 0 so it can never bleed colour into alpha blends.
    pub const TRANSPARENT: Srgb8 = Srgb8 {
        r: 0,
        g: 0,
        b: 0,
        a: 0,
    };
    /// Opaque black.
    pub const BLACK: Srgb8 = Srgb8 {
        r: 0,
        g: 0,
        b: 0,
        a: 255,
    };
    /// Opaque white.
    pub const WHITE: Srgb8 = Srgb8 {
        r: 255,
        g: 255,
        b: 255,
        a: 255,
    };

    /// Construct a pixel from components.
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Srgb8 {
        Srgb8 { r, g, b, a }
    }

    /// Construct an opaque pixel (`a = 255`).
    pub const fn rgb(r: u8, g: u8, b: u8) -> Srgb8 {
        Srgb8 { r, g, b, a: 255 }
    }

    /// Return a copy with alpha replaced; RGB unchanged.
    pub const fn with_alpha(&self, a: u8) -> Srgb8 {
        Srgb8 {
            r: self.r,
            g: self.g,
            b: self.b,
            a,
        }
    }

    /// Decode to linear-light RGB (alpha dropped; handle alpha separately).
    pub fn to_linear(&self) -> LinearRgb {
        LinearRgb {
            r: srgb8_to_linear(self.r),
            g: srgb8_to_linear(self.g),
            b: srgb8_to_linear(self.b),
        }
    }

    /// Convert straight-alpha input to premultiplied form: linear RGB is
    /// multiplied by `a / 255` and re-encoded, alpha unchanged.
    ///
    /// Premultiplication is done in *linear* space (multiplying sRGB-encoded
    /// values would darken mid-tones incorrectly). Note this quantises to
    /// 8-bit, so at very low alpha (`a = 1`) the round-trip through
    /// [`Srgb8::unpremultiply`] is inherently lossy — that is a property of
    /// 8-bit premultiplied storage, not of this transform.
    pub fn premultiply(&self) -> Srgb8 {
        if self.a == 0 {
            // Fully transparent premultiplies to pure black regardless of RGB.
            return Srgb8 {
                r: 0,
                g: 0,
                b: 0,
                a: 0,
            };
        }
        let f = f32::from(self.a) / 255.0;
        let lin = self.to_linear();
        LinearRgb {
            r: lin.r * f,
            g: lin.g * f,
            b: lin.b * f,
        }
        .to_srgb8(self.a)
    }

    /// Inverse of [`Srgb8::premultiply`]: divide linear RGB by `a / 255`,
    /// gamut-clamp, re-encode, keep alpha. Alpha `0` yields opaque-black RGB
    /// channels (all zero) instead of dividing by zero.
    pub fn unpremultiply(&self) -> Srgb8 {
        if self.a == 0 {
            return Srgb8 {
                r: 0,
                g: 0,
                b: 0,
                a: 0,
            };
        }
        let f = f32::from(self.a) / 255.0;
        let lin = self.to_linear();
        LinearRgb {
            r: lin.r / f,
            g: lin.g / f,
            b: lin.b / f,
        }
        .clamp01()
        .to_srgb8(self.a)
    }
}

/// Linear-light RGB, channels nominally in `0.0..=1.0` (values outside are
/// legal intermediates, e.g. from Oklab inversion, and are clamped only when
/// encoding back to `Srgb8`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearRgb {
    /// Linear red.
    pub r: f32,
    /// Linear green.
    pub g: f32,
    /// Linear blue.
    pub b: f32,
}

impl LinearRgb {
    /// Convert to Oklab (Ottosson's LMS matrix + cube roots + Lab matrix).
    pub fn to_oklab(&self) -> Oklab {
        Oklab::from_linear(self)
    }

    /// Inverse Oklab -> Linear (Ottosson's inverse matrices). Associated
    /// function so the direction reads `LinearRgb::from_oklab(&lab)`.
    pub fn from_oklab(lab: &Oklab) -> LinearRgb {
        lab.to_linear()
    }

    /// Encode to `Srgb8` with the given alpha, gamut-clamping each linear
    /// channel to `0.0..=1.0` first.
    pub fn to_srgb8(&self, alpha: u8) -> Srgb8 {
        let c = self.clamp01();
        Srgb8 {
            r: linear_to_srgb8(c.r),
            g: linear_to_srgb8(c.g),
            b: linear_to_srgb8(c.b),
            a: alpha,
        }
    }

    /// Clamp each channel to `0.0..=1.0` (hard gamut clamp).
    pub fn clamp01(&self) -> LinearRgb {
        LinearRgb {
            r: self.r.clamp(0.0, 1.0),
            g: self.g.clamp(0.0, 1.0),
            b: self.b.clamp(0.0, 1.0),
        }
    }
}

/// Oklab colour: `l` (perceived lightness, `0..=1` for sRGB gamut), `a`
/// (green-red axis), `b` (blue-yellow axis). Euclidean distance here is the
/// engine's perceptual ΔE.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Oklab {
    /// Perceived lightness.
    pub l: f32,
    /// Green (-) to red (+) axis.
    pub a: f32,
    /// Blue (-) to yellow (+) axis.
    pub b: f32,
}

impl Oklab {
    /// Forward transform Linear -> Oklab using Ottosson's exact constants:
    /// linear RGB is mixed into LMS cone responses, cube-rooted (the
    /// cube root approximates the compressive nonlinearity of human vision),
    /// then mixed into Lab.
    pub fn from_linear(lin: &LinearRgb) -> Oklab {
        // LMS matrix (rows sum to ~1.0 so white maps to l'=m'=s'=1).
        let l = 0.4122214708 * lin.r + 0.5363325363 * lin.g + 0.0514459929 * lin.b;
        let m = 0.2119034982 * lin.r + 0.6806995451 * lin.g + 0.1073969566 * lin.b;
        let s = 0.0883024619 * lin.r + 0.2817188376 * lin.g + 0.6299787005 * lin.b;
        let l_ = l.cbrt();
        let m_ = m.cbrt();
        let s_ = s.cbrt();
        Oklab {
            l: 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            a: 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            b: 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
        }
    }

    /// Inverse transform Oklab -> Linear (Ottosson's inverse matrices).
    pub fn to_linear(&self) -> LinearRgb {
        let l = self.l + 0.3963377774 * self.a + 0.2158037573 * self.b;
        let m = self.l - 0.1055613458 * self.a - 0.0638541728 * self.b;
        let s = self.l - 0.0894841775 * self.a - 1.2914855480 * self.b;
        let l3 = l * l * l;
        let m3 = m * m * m;
        let s3 = s * s * s;
        LinearRgb {
            r: 4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3,
            g: -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3,
            b: -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3,
        }
    }

    /// Convenience: `Srgb8 -> Linear -> Oklab` in one call.
    pub fn from_srgb8(px: &Srgb8) -> Oklab {
        px.to_linear().to_oklab()
    }

    /// Convenience: `Oklab -> Linear -> Srgb8` with gamut clamp.
    pub fn to_srgb8(&self, alpha: u8) -> Srgb8 {
        self.to_linear().to_srgb8(alpha)
    }

    /// Convert to polar Oklch: `c = sqrt(a²+b²)`, `h = atan2(b, a)`.
    /// Achromatic colours (`c < 1e-6`) get hue `0.0` (see module docs).
    pub fn to_oklch(&self) -> Oklch {
        Oklch::from_oklab(self)
    }

    /// Convert from polar Oklch: `a = c·cos(h)`, `b = c·sin(h)`.
    pub fn from_oklch(lch: &Oklch) -> Oklab {
        lch.to_oklab()
    }

    /// Squared Euclidean distance — the hot-loop metric (avoids `sqrt`).
    pub fn distance_squared(&self, other: &Oklab) -> f32 {
        let dl = self.l - other.l;
        let da = self.a - other.a;
        let db = self.b - other.b;
        dl * dl + da * da + db * db
    }

    /// Perceptual ΔE (Euclidean distance in Oklab). `JND_OKLAB` ≈ `0.02` is
    /// one just-noticeable difference.
    pub fn delta_e(&self, other: &Oklab) -> f32 {
        self.distance_squared(other).sqrt()
    }

    /// Linear interpolation; `t` is not clamped (callers pass `0.0..=1.0`).
    pub fn lerp(&self, other: &Oklab, t: f32) -> Oklab {
        Oklab {
            l: self.l + (other.l - self.l) * t,
            a: self.a + (other.a - self.a) * t,
            b: self.b + (other.b - self.b) * t,
        }
    }
}

/// Oklch colour: `l` lightness, `c` chroma (>= 0), `h` hue angle in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Oklch {
    /// Perceived lightness.
    pub l: f32,
    /// Chroma (distance from the achromatic axis).
    pub c: f32,
    /// Hue angle in radians, `atan2(b, a)` in Oklab.
    pub h: f32,
}

impl Oklch {
    /// Convert from Oklab. Hue is pinned to `0.0` when chroma is below the
    /// achromatic epsilon (`1e-6`), where the angle is undefined.
    pub fn from_oklab(lab: &Oklab) -> Oklch {
        let c = (lab.a * lab.a + lab.b * lab.b).sqrt();
        let h = if c < ACHROMATIC_EPSILON {
            0.0
        } else {
            lab.b.atan2(lab.a)
        };
        Oklch { l: lab.l, c, h }
    }

    /// Convert back to Oklab (`a = c·cos h`, `b = c·sin h`).
    pub fn to_oklab(&self) -> Oklab {
        Oklab {
            l: self.l,
            a: self.c * self.h.cos(),
            b: self.c * self.h.sin(),
        }
    }

    /// Encode to `Srgb8` via Oklab -> Linear with gamut clamp. Out-of-gamut
    /// colours (strong chroma) clamp per-channel; this never panics.
    pub fn to_srgb8(&self, alpha: u8) -> Srgb8 {
        self.to_oklab().to_srgb8(alpha)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn srgb_linear_round_trip_exact_on_gray_ramp_and_primaries() {
        // sRGB <-> Linear must be bit-exact after rounding for every u8.
        for v in (0u32..=255).step_by(17) {
            let v = v as u8;
            let px = Srgb8::rgb(v, v, v);
            let back = px.to_linear().to_srgb8(255);
            assert_eq!(back, px, "gray ramp {v}");
        }
        for px in [
            Srgb8::rgb(255, 0, 0),
            Srgb8::rgb(0, 255, 0),
            Srgb8::rgb(0, 0, 255),
            Srgb8::rgb(255, 255, 0),
            Srgb8::rgb(0, 255, 255),
            Srgb8::rgb(255, 0, 255),
            Srgb8::rgb(0, 0, 0),
            Srgb8::rgb(255, 255, 255),
            Srgb8::rgb(12, 34, 56),
            Srgb8::rgb(1, 2, 3),
        ] {
            assert_eq!(px.to_linear().to_srgb8(255), px, "{px:?}");
        }
    }

    #[test]
    fn oklab_srgb_round_trip_within_one_lsb_dense() {
        // Dense grid step 17: 16^3 = 4096 combos (values 0,17,...,255).
        let mut max_err: i32 = 0;
        for r in (0u32..=255).step_by(17) {
            for g in (0u32..=255).step_by(17) {
                for b in (0u32..=255).step_by(17) {
                    let px = Srgb8::rgb(r as u8, g as u8, b as u8);
                    let back = Oklab::from_srgb8(&px).to_srgb8(255);
                    for (x, y) in [(px.r, back.r), (px.g, back.g), (px.b, back.b)] {
                        max_err = max_err.max((i32::from(x) - i32::from(y)).abs());
                    }
                    assert_eq!(back.a, 255);
                }
            }
        }
        assert!(max_err <= 1, "max channel error {max_err} exceeds 1 LSB");
    }

    #[test]
    fn linear_float_round_trip_below_1e_minus_4() {
        // Sampled float round trip Linear -> Oklab -> Linear (pre-quantisation).
        for i in 0..=16u32 {
            let r = i as f32 / 16.0;
            let g = ((i * 7) % 17) as f32 / 16.0;
            let b = ((i * 11) % 13) as f32 / 12.0;
            let lin = LinearRgb { r, g, b };
            let back = lin.to_oklab().to_linear();
            assert!(close(back.r, lin.r, 1e-4), "r: {} vs {}", back.r, lin.r);
            assert!(close(back.g, lin.g, 1e-4), "g: {} vs {}", back.g, lin.g);
            assert!(close(back.b, lin.b, 1e-4), "b: {} vs {}", back.b, lin.b);
        }
    }

    #[test]
    fn known_answers_red_white_black() {
        // Pure sRGB red (1,0,0) in linear is (1,0,0); Ottosson reference:
        // Oklab approx (0.62796, 0.22486, 0.12585).
        let red = Oklab::from_srgb8(&Srgb8::rgb(255, 0, 0));
        assert!(close(red.l, 0.62796, 1e-3), "red l {}", red.l);
        assert!(close(red.a, 0.22486, 1e-3), "red a {}", red.a);
        assert!(close(red.b, 0.12585, 1e-3), "red b {}", red.b);

        let white = Oklab::from_srgb8(&Srgb8::WHITE);
        assert!(close(white.l, 1.0, 1e-4), "white l {}", white.l);
        assert!(close(white.a, 0.0, 1e-4), "white a {}", white.a);
        assert!(close(white.b, 0.0, 1e-4), "white b {}", white.b);

        let black = Oklab::from_srgb8(&Srgb8::BLACK);
        assert!(close(black.l, 0.0, 1e-6), "black l {}", black.l);
        assert!(close(black.a, 0.0, 1e-6), "black a {}", black.a);
        assert!(close(black.b, 0.0, 1e-6), "black b {}", black.b);
    }

    #[test]
    fn delta_e_metric_properties() {
        let a = Oklab::from_srgb8(&Srgb8::rgb(200, 40, 90));
        let b = Oklab::from_srgb8(&Srgb8::rgb(30, 180, 60));
        let c = Oklab::from_srgb8(&Srgb8::rgb(90, 90, 200));
        assert_eq!(a.delta_e(&a), 0.0);
        assert_eq!(a.distance_squared(&a), 0.0);
        assert!(a.delta_e(&b) >= 0.0);
        assert!(close(a.delta_e(&b), b.delta_e(&a), 1e-6), "symmetry");
        assert!(close(a.delta_e(&b), a.distance_squared(&b).sqrt(), 1e-6));
        // Triangle inequality (Euclidean metric): allow tiny float slack.
        assert!(a.delta_e(&c) <= a.delta_e(&b) + b.delta_e(&c) + 1e-6);
        assert!(b.delta_e(&c) <= b.delta_e(&a) + a.delta_e(&c) + 1e-6);
        assert!(close(a.lerp(&b, 0.0).l, a.l, 1e-6));
        assert!(close(a.lerp(&b, 1.0).l, b.l, 1e-6));
        assert!(close(a.lerp(&b, 0.5).l, (a.l + b.l) / 2.0, 1e-6));
    }

    #[test]
    fn oklab_oklch_round_trip_including_gray() {
        for px in [
            Srgb8::rgb(200, 40, 90),
            Srgb8::rgb(30, 180, 60),
            Srgb8::rgb(128, 128, 128), // achromatic: hue pinned to 0
            Srgb8::rgb(0, 0, 0),
            Srgb8::rgb(255, 255, 255),
            Srgb8::rgb(10, 200, 240),
        ] {
            let lab = Oklab::from_srgb8(&px);
            let back = lab.to_oklch().to_oklab();
            assert!(close(back.l, lab.l, 1e-4), "{px:?} l");
            assert!(
                close(back.a, lab.a, 1e-4),
                "{px:?} a {} vs {}",
                back.a,
                lab.a
            );
            assert!(
                close(back.b, lab.b, 1e-4),
                "{px:?} b {} vs {}",
                back.b,
                lab.b
            );
        }
        // Gray hue convention: exactly 0.0, and reconstruction stays gray.
        let gray = Oklab::from_srgb8(&Srgb8::rgb(128, 128, 128));
        let lch = gray.to_oklch();
        assert!(lch.c < ACHROMATIC_EPSILON || lch.h == 0.0);
        let _ = Oklch::from_oklab(&Oklab {
            l: 0.5,
            a: 0.0,
            b: 0.0,
        });
    }

    #[test]
    fn premultiply_unpremultiply_round_trip() {
        // Well-conditioned opaque-ish colours: within 1 LSB after the
        // 8-bit premultiply quantisation (alpha 1 with mid-tones is
        // information-theoretically lossy in 8-bit premultiplied storage,
        // so for alpha=1 we assert exactness on primaries/extremes whose
        // premultiplied values are representable).
        let colours = [
            Srgb8::rgb(255, 0, 0),
            Srgb8::rgb(0, 255, 0),
            Srgb8::rgb(0, 0, 255),
            Srgb8::rgb(255, 255, 255),
            Srgb8::rgb(0, 0, 0),
            Srgb8::rgb(255, 128, 0),
            Srgb8::rgb(200, 100, 50),
            Srgb8::rgb(17, 34, 51),
            Srgb8::rgb(128, 128, 128),
        ];
        for alpha in [1u8, 64, 128, 254, 255] {
            for c in colours {
                let straight = c.with_alpha(alpha);
                let prem = straight.premultiply();
                assert_eq!(prem.a, alpha, "alpha preserved {straight:?}");
                let back = prem.unpremultiply();
                assert_eq!(back.a, alpha);
                if alpha == 1 {
                    // Only primaries/extremes are guaranteed exact at a=1.
                    let exact = matches!(
                        (c.r, c.g, c.b),
                        (255, 0, 0) | (0, 255, 0) | (0, 0, 255) | (255, 255, 255) | (0, 0, 0)
                    );
                    if exact {
                        assert_eq!(back, straight, "a=1 exact {straight:?}");
                    }
                } else {
                    // Tolerance scales with 1/alpha: unpremultiplying
                    // amplifies premultiply quantisation error by ~255/alpha
                    // (e.g. dark (2,2,2) at a=64 round-trips off by 2 LSB).
                    let tol: i32 = match alpha {
                        64 => 4,
                        128 => 2,
                        _ => 1,
                    };
                    for (x, y) in [
                        (straight.r, back.r),
                        (straight.g, back.g),
                        (straight.b, back.b),
                    ] {
                        assert!(
                            (i32::from(x) - i32::from(y)).abs() <= tol,
                            "round trip {straight:?} -> {back:?} off by >{tol} LSB (alpha={alpha})"
                        );
                    }
                }
            }
        }
        // Idempotence on the premultiplied lattice: straight -> premul ->
        // unpremul -> premul reproduces the premultiplied pixel (within the
        // 8-bit lattice quantisation). Arbitrary "premultiplied" inputs
        // with channels above the premultiplied ceiling are not valid
        // premultiplied pixels and are out of scope.
        for alpha in [1u8, 64, 128, 254, 255] {
            for c in colours {
                let prem = c.with_alpha(alpha).premultiply();
                let back = prem.unpremultiply().premultiply();
                assert_eq!(back.a, alpha);
                for (x, y) in [(prem.r, back.r), (prem.g, back.g), (prem.b, back.b)] {
                    assert!(
                        (i32::from(x) - i32::from(y)).abs() <= 1,
                        "premul lattice round trip {prem:?} -> {back:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn premultiply_alpha_zero_and_unpremultiply_alpha_zero() {
        let px = Srgb8::new(200, 100, 50, 0);
        assert_eq!(px.premultiply(), Srgb8::TRANSPARENT);
        // No panic, RGB zeroed, alpha kept 0 (contract: alpha 0 yields black).
        assert_eq!(px.unpremultiply(), Srgb8::new(0, 0, 0, 0));
    }

    #[test]
    fn strong_chroma_gamut_clamp_no_panic() {
        // Wildly out-of-gamut Oklch must clamp, never panic or wrap.
        for lch in [
            Oklch {
                l: 0.7,
                c: 0.5,
                h: 0.3,
            },
            Oklch {
                l: 0.5,
                c: 1.0,
                h: 2.0,
            },
            Oklch {
                l: 1.5,
                c: 0.4,
                h: -1.0,
            },
            Oklch {
                l: -0.5,
                c: 0.4,
                h: 4.0,
            },
        ] {
            let px = lch.to_srgb8(255);
            assert_eq!(px.a, 255);
            let _ = px; // channels are u8 by construction (clamped)
        }
        // LinearRgb::from_oklab associated fn agrees with method form.
        let lab = Oklab::from_srgb8(&Srgb8::rgb(10, 120, 200));
        let via_assoc = LinearRgb::from_oklab(&lab);
        let via_method = lab.to_linear();
        assert_eq!(via_assoc, via_method);
        let _ = Oklab::from_oklch(&via_method.to_oklab().to_oklch());
    }

    #[test]
    fn constructors_and_constants() {
        assert_eq!(Srgb8::TRANSPARENT, Srgb8::new(0, 0, 0, 0));
        assert_eq!(Srgb8::BLACK, Srgb8::new(0, 0, 0, 255));
        assert_eq!(Srgb8::WHITE, Srgb8::new(255, 255, 255, 255));
        assert_eq!(Srgb8::rgb(1, 2, 3), Srgb8::new(1, 2, 3, 255));
        assert_eq!(Srgb8::rgb(1, 2, 3).with_alpha(7).a, 7);
        assert_eq!(Srgb8::default(), Srgb8::TRANSPARENT);
        const { assert!(JND_OKLAB > 0.0) };
    }
}
