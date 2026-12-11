//! Encoder layers of the entity Transformer (ai/entity_net.py, format brass-entity-1) for in-browser
//! play, compiled to WebAssembly with SIMD:
//! RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd" cargo build --release --target wasm32-unknown-unknown.
//! engine/src/ai/entity.ts builds the tokens and runs the heads; this does the heavy part:
//!   per layer: h += out(attn(LN1 h)); h += W2 gelu(W1 LN2 h); then the final LayerNorm.
//! Weights are given transposed ([in][out]) so the inner loops vectorise over outputs.
//! Memory: the caller allocates with `alloc` and writes the weights once (`set_weights`), then per
//! evaluation writes the tokens into `h` and calls `encode`.
#![allow(clippy::missing_safety_doc)]

use core::arch::wasm32::*;

static mut W: *const f32 = core::ptr::null();
static mut CFG: (usize, usize, usize, usize) = (0, 0, 0, 0); // d, layers, heads, tokens
static mut SCRATCH: Vec<f32> = Vec::new();

#[no_mangle]
pub extern "C" fn alloc(n: usize) -> *mut f32 {
	let mut v = vec![0f32; n];
	let p = v.as_mut_ptr();
	core::mem::forget(v);
	p
}

/// Weight block per layer (all [in][out]): n1w d, n1b d, qkv_w d*3d, qkv_b 3d, out_w d*d, out_b d,
/// n2w d, n2b d, ff1_w d*4d, ff1_b 4d, ff2_w 4d*d, ff2_b d; after the layers: norm w d, norm b d.
#[no_mangle]
pub unsafe extern "C" fn set_weights(w: *const f32, d: usize, layers: usize, heads: usize, tokens: usize) {
	W = w;
	CFG = (d, layers, heads, tokens);
	// x (T*d), qkv (T*3d), att (T*d), ff (T*4d), scores (T)
	SCRATCH = vec![0f32; tokens * d * 9 + tokens + 8];
}

pub const fn layer_size(d: usize) -> usize {
	2 * d + 3 * d * d + 3 * d + d * d + d + 2 * d + 4 * d * d + 4 * d + 4 * d * d + d
}

/// rows of x per register block, and 4-lane vectors of outputs per block (R x C accumulators plus C
/// weight vectors in registers). Measured 2026-11-20 on E4 in node, ms per evaluation:
/// 4x2 5.3, 3x4 5.5, 8x1 5.6, 4x4 5.9, 6x2 5.9 (4x4 before the vector exp/GELU: 8.2)
const R: usize = 4;
const C: usize = 2;

/// a + b * c; fused where the CPU has FMA when built with +relaxed-simd
#[inline(always)]
unsafe fn madd(a: v128, b: v128, c: v128) -> v128 {
	#[cfg(target_feature = "relaxed-simd")]
	{
		f32x4_relaxed_madd(b, c, a)
	}
	#[cfg(not(target_feature = "relaxed-simd"))]
	{
		f32x4_add(a, f32x4_mul(b, c))
	}
}

/// y[t][o] = b[o] + sum_i x[t][i] wt[i][o] for t < rows; n_out a multiple of 16
unsafe fn matmul(x: *const f32, rows: usize, n_in: usize, wt: *const f32, b: *const f32, n_out: usize, y: *mut f32) {
	let mut t = 0;
	while t + R <= rows {
		let x0 = x.add(t * n_in);
		let mut o = 0;
		while o < n_out {
			let mut acc = [[f32x4_splat(0.0); C]; R];
			for i in 0..n_in {
				let wr = wt.add(i * n_out + o);
				let mut w = [f32x4_splat(0.0); C];
				for c in 0..C {
					w[c] = v128_load(wr.add(4 * c) as *const v128);
				}
				for r in 0..R {
					let xv = f32x4_splat(*x0.add(r * n_in + i));
					for c in 0..C {
						acc[r][c] = madd(acc[r][c], xv, w[c]);
					}
				}
			}
			for r in 0..R {
				let yr = y.add((t + r) * n_out + o);
				for c in 0..C {
					let bv = v128_load(b.add(o + 4 * c) as *const v128);
					v128_store(yr.add(4 * c) as *mut v128, f32x4_add(acc[r][c], bv));
				}
			}
			o += 4 * C;
		}
		t += R;
	}
	while t < rows {
		let x0 = x.add(t * n_in);
		let mut o = 0;
		while o < n_out {
			let mut acc = [f32x4_splat(0.0); 4];
			for i in 0..n_in {
				let wr = wt.add(i * n_out + o);
				let xv = f32x4_splat(*x0.add(i));
				for c in 0..4 {
					acc[c] = f32x4_add(acc[c], f32x4_mul(xv, v128_load(wr.add(4 * c) as *const v128)));
				}
			}
			let yr = y.add(t * n_out + o);
			for c in 0..4 {
				v128_store(yr.add(4 * c) as *mut v128, f32x4_add(acc[c], v128_load(b.add(o + 4 * c) as *const v128)));
			}
			o += 16;
		}
		t += 1;
	}
}

unsafe fn layer_norm(x: *const f32, rows: usize, d: usize, g: *const f32, b: *const f32, y: *mut f32) {
	for t in 0..rows {
		let xr = x.add(t * d);
		let mut mu = 0f64;
		for i in 0..d {
			mu += *xr.add(i) as f64;
		}
		mu /= d as f64;
		let mut v = 0f64;
		for i in 0..d {
			let z = *xr.add(i) as f64 - mu;
			v += z * z;
		}
		let inv = 1.0 / (v / d as f64 + 1e-5).sqrt();
		let yr = y.add(t * d);
		for i in 0..d {
			*yr.add(i) = ((*xr.add(i) as f64 - mu) * inv) as f32 * *g.add(i) + *b.add(i);
		}
	}
}

/// e^x for 4 lanes: x = n ln2 + r, |r| <= ln2/2, degree-6 Taylor polynomial (relative error ~2e-7)
#[inline]
unsafe fn exp4(x: v128) -> v128 {
	let x = f32x4_max(f32x4_min(x, f32x4_splat(88.0)), f32x4_splat(-87.0));
	let n = f32x4_nearest(f32x4_mul(x, f32x4_splat(core::f32::consts::LOG2_E)));
	let r = f32x4_sub(f32x4_sub(x, f32x4_mul(n, f32x4_splat(0.693_145_75))), f32x4_mul(n, f32x4_splat(1.428_606_8e-6)));
	let mut p = f32x4_splat(1.0 / 720.0);
	for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
		p = f32x4_add(f32x4_mul(p, r), f32x4_splat(c));
	}
	let pow2 = i32x4_shl(i32x4_add(i32x4_trunc_sat_f32x4(n), i32x4_splat(127)), 23);
	f32x4_mul(p, pow2)
}

/// exact GELU 0.5 x (1 + erf(x / sqrt 2)) for 4 lanes; erf by Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7)
#[inline]
unsafe fn gelu4(x: v128) -> v128 {
	let z = f32x4_mul(x, f32x4_splat(core::f32::consts::FRAC_1_SQRT_2));
	let a = f32x4_abs(z);
	let t = f32x4_div(f32x4_splat(1.0), f32x4_add(f32x4_splat(1.0), f32x4_mul(f32x4_splat(0.327_591_1), a)));
	let mut p = f32x4_splat(1.061_405_429);
	for c in [-1.453_152_027, 1.421_413_741, -0.284_496_736, 0.254_829_592] {
		p = f32x4_add(f32x4_mul(p, t), f32x4_splat(c));
	}
	p = f32x4_mul(p, t);
	let e = f32x4_sub(f32x4_splat(1.0), f32x4_mul(p, exp4(f32x4_neg(f32x4_mul(a, a)))));
	// erf is odd: copy the sign of z
	let sign = v128_and(z, f32x4_splat(-0.0));
	let erf = v128_or(e, sign);
	f32x4_mul(f32x4_mul(f32x4_splat(0.5), x), f32x4_add(f32x4_splat(1.0), erf))
}

#[inline]
unsafe fn dot(a: *const f32, b: *const f32, n: usize) -> f32 {
	let mut acc = f32x4_splat(0.0);
	let mut i = 0;
	while i < n {
		acc = f32x4_add(acc, f32x4_mul(v128_load(a.add(i) as *const v128), v128_load(b.add(i) as *const v128)));
		i += 4;
	}
	f32x4_extract_lane::<0>(acc) + f32x4_extract_lane::<1>(acc) + f32x4_extract_lane::<2>(acc) + f32x4_extract_lane::<3>(acc)
}

/// Runs every encoder layer and the final LayerNorm on h (tokens x d), in place.
#[no_mangle]
pub unsafe extern "C" fn encode(h: *mut f32) {
	let (d, layers, heads, tt) = CFG;
	let s = (*core::ptr::addr_of_mut!(SCRATCH)).as_mut_ptr();
	let x = s;
	let qkv = x.add(tt * d);
	let att = qkv.add(tt * 3 * d);
	let ff = att.add(tt * d);
	let scores = ff.add(tt * 4 * d);
	let hd = d / heads;
	let scale = 1.0 / (hd as f32).sqrt();
	let mut w = W;
	for _ in 0..layers {
		let (n1w, n1b) = (w, w.add(d));
		let qkv_w = w.add(2 * d);
		let qkv_b = qkv_w.add(3 * d * d);
		let out_w = qkv_b.add(3 * d);
		let out_b = out_w.add(d * d);
		let (n2w, n2b) = (out_b.add(d), out_b.add(2 * d));
		let ff1_w = out_b.add(3 * d);
		let ff1_b = ff1_w.add(4 * d * d);
		let ff2_w = ff1_b.add(4 * d);
		let ff2_b = ff2_w.add(4 * d * d);
		w = ff2_b.add(d);

		layer_norm(h, tt, d, n1w, n1b, x);
		matmul(x, tt, d, qkv_w, qkv_b, 3 * d, qkv);
		for head in 0..heads {
			for i in 0..tt {
				let q = qkv.add(i * 3 * d + head * hd);
				let mut mx = f32::NEG_INFINITY;
				for j in 0..tt {
					let v = dot(q, qkv.add(j * 3 * d + d + head * hd), hd) * scale;
					*scores.add(j) = v;
					if v > mx {
						mx = v;
					}
				}
				// tokens is a multiple of 4 (72)
				let mxv = f32x4_splat(mx);
				let mut zv = f32x4_splat(0.0);
				let mut j = 0;
				while j < tt {
					let e = exp4(f32x4_sub(v128_load(scores.add(j) as *const v128), mxv));
					v128_store(scores.add(j) as *mut v128, e);
					zv = f32x4_add(zv, e);
					j += 4;
				}
				let z = f32x4_extract_lane::<0>(zv) + f32x4_extract_lane::<1>(zv) + f32x4_extract_lane::<2>(zv) + f32x4_extract_lane::<3>(zv);
				let a = att.add(i * d + head * hd);
				let mut acc = [f32x4_splat(0.0); 8];
				let nv = hd / 4;
				for j in 0..tt {
					let p = f32x4_splat(*scores.add(j) / z);
					let v = qkv.add(j * 3 * d + 2 * d + head * hd);
					for c in 0..nv {
						acc[c] = f32x4_add(acc[c], f32x4_mul(p, v128_load(v.add(4 * c) as *const v128)));
					}
				}
				for c in 0..nv {
					v128_store(a.add(4 * c) as *mut v128, acc[c]);
				}
			}
		}
		matmul(att, tt, d, out_w, out_b, d, x);
		for i in 0..tt * d {
			*h.add(i) += *x.add(i);
		}
		layer_norm(h, tt, d, n2w, n2b, x);
		matmul(x, tt, d, ff1_w, ff1_b, 4 * d, ff);
		let mut i = 0;
		while i < tt * 4 * d {
			v128_store(ff.add(i) as *mut v128, gelu4(v128_load(ff.add(i) as *const v128)));
			i += 4;
		}
		matmul(ff, tt, 4 * d, ff2_w, ff2_b, d, x);
		for i in 0..tt * d {
			*h.add(i) += *x.add(i);
		}
	}
	layer_norm(h, tt, d, w, w.add(d), x);
	core::ptr::copy_nonoverlapping(x, h, tt * d);
}
