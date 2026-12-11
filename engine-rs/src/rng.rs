// sfc32, bit-identical to src/rng.ts.

pub type Rng = [u32; 4];

pub fn seed_rng(seed: u32) -> Rng {
	let mut s: Rng = [0x9e3779b9, 0x243f6a88, 0xb7e15162, seed];
	for _ in 0..15 {
		next_u32(&mut s);
	}
	s
}

#[inline]
pub fn next_u32(s: &mut Rng) -> u32 {
	let [a, b, c, d] = *s;
	let r = a.wrapping_add(b).wrapping_add(d);
	let d2 = d.wrapping_add(1);
	let a2 = b ^ (b >> 9);
	let b2 = c.wrapping_add(c << 3);
	let c1 = (c << 21) | (c >> 11);
	let c2 = c1.wrapping_add(r);
	*s = [a2, b2, c2, d2];
	r
}

// Math.floor((nextU32(s) / 4294967296) * n), in f64 like the TypeScript
#[inline]
pub fn rand_int(s: &mut Rng, n: usize) -> usize {
	((next_u32(s) as f64 / 4294967296.0) * n as f64).floor() as usize
}

pub fn shuffle<T>(arr: &mut [T], s: &mut Rng) {
	let mut i = arr.len();
	while i > 1 {
		i -= 1;
		let j = rand_int(s, i + 1);
		arr.swap(i, j);
	}
}

// (nextU32(rng) + 0.5) / 4294967296 (az.ts) and nextU32(rng) / 4294967296 (selfplay.ts)
#[inline]
pub fn uniform_half(s: &mut Rng) -> f64 {
	(next_u32(s) as f64 + 0.5) / 4294967296.0
}

#[inline]
pub fn uniform(s: &mut Rng) -> f64 {
	next_u32(s) as f64 / 4294967296.0
}
