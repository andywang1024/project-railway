// Training records, byte-compatible with engine/tools/records.ts (format brass-records-2).

use crate::data::*;
use crate::encoding::flat_tokens;
use crate::game::{State, Step};
use crate::observation::{encode_into, obs_hash, obs_size};

pub const RECORD_FORMAT: &str = "brass-records-2";
pub const ACTION_VERSION: i32 = 1;
const SEATS: usize = 4;

// f32 -> IEEE half, round to nearest even (what Float16Array does with an f32 value).
pub fn f32_to_f16(x: f32) -> u16 {
	let b = x.to_bits();
	let sign = ((b >> 16) & 0x8000) as u16;
	let exp = ((b >> 23) & 0xff) as i32;
	let mant = b & 0x7fffff;
	if exp == 255 {
		return sign | if mant != 0 { 0x7e00 } else { 0x7c00 };
	}
	let e = exp - 127 + 15;
	if e >= 31 {
		return sign | 0x7c00;
	}
	if e <= 0 {
		if e < -10 {
			return sign;
		}
		let m = mant | 0x800000;
		let shift = (14 - e) as u32;
		let half = 1u32 << (shift - 1);
		let rem = m & ((1u32 << shift) - 1);
		let mut r = m >> shift;
		if rem > half || (rem == half && (r & 1) == 1) {
			r += 1;
		}
		return sign | r as u16;
	}
	let mut r = ((e as u32) << 10) | (mant >> 13);
	let rem = mant & 0x1fff;
	if rem > 0x1000 || (rem == 0x1000 && (r & 1) == 1) {
		r += 1;
	}
	sign | r as u16
}

struct Sample {
	obs: Vec<f32>,
	me: usize,
	q: [f32; SEATS],
	tokens: Vec<u8>,
	policy: Vec<f32>,
	value: [f32; SEATS],
	aux: [f32; SEATS],
	game: i32,
}

pub struct RecordWriter {
	// observation layout level of the recorded network
	pub ext: u8,
	pending: Vec<Sample>,
	done: Vec<Sample>,
}

fn rotated_q(s: &State, me: usize, root_value: Option<&[f64; 4]>) -> [f32; SEATS] {
	match root_value {
		None => [f32::NAN; SEATS],
		Some(rv) => {
			let mut q = [0f32; SEATS];
			let n = s.num_players;
			for k in 0..n {
				q[k] = rv[(me + k) % n] as f32;
			}
			q
		}
	}
}

impl RecordWriter {
	pub fn new(ext: u8) -> Self {
		RecordWriter { ext, pending: Vec::new(), done: Vec::new() }
	}

	fn obs(&self, s: &State, me: usize) -> Vec<f32> {
		let mut v = vec![0f32; obs_size(self.ext)];
		encode_into(s, me, self.ext, &mut v);
		v
	}

	pub fn add(&mut self, s: &State, me: usize, steps: &[Step], visits: &[u32], root_value: Option<&[f64; 4]>) {
		let total: f64 = visits.iter().map(|&v| v as f64).sum();
		let mut tokens = vec![POLICY_SIZE as u8; steps.len() * MAX_TOKENS];
		for (i, st) in steps.iter().enumerate() {
			let (t, n) = flat_tokens(st);
			for j in 0..n {
				tokens[i * MAX_TOKENS + j] = t[j] as u8;
			}
		}
		let policy = visits.iter().map(|&v| (v as f64 / total) as f32).collect();
		let obs = self.obs(s, me);
		self.pending.push(Sample { obs, me, q: rotated_q(s, me, root_value), tokens, policy, value: [0.0; SEATS], aux: [0.0; SEATS], game: 0 });
	}

	pub fn add_value_only(&mut self, s: &State, me: usize, root_value: Option<&[f64; 4]>) {
		let obs = self.obs(s, me);
		self.pending.push(Sample { obs, me, q: rotated_q(s, me, root_value), tokens: Vec::new(), policy: Vec::new(), value: [0.0; SEATS], aux: [0.0; SEATS], game: 0 });
	}

	pub fn finish_game(&mut self, s: &State, game: i64) {
		let r = s.result.as_ref().expect("game not over");
		let n = s.num_players;
		let mut mean = 0f64;
		for q in 0..n {
			mean += r.vp[q] as f64;
		}
		mean /= n as f64;
		for mut p in self.pending.drain(..) {
			for k in 0..n {
				let q = (p.me + k) % n;
				p.value[k] = r.shares[q] as f32;
				p.aux[k] = ((r.vp[q] as f64 - mean) / 20.0) as f32;
			}
			p.game = game as i32;
			self.done.push(p);
		}
	}

	pub fn absorb(&mut self, other: RecordWriter) {
		assert_eq!(self.ext, other.ext, "records of different observation layouts");
		self.done.extend(other.done);
	}

	pub fn samples(&self) -> usize {
		self.done.len()
	}

	pub fn to_bytes(&self) -> Vec<u8> {
		let n = self.done.len();
		let t: usize = self.done.iter().map(|d| d.policy.len()).sum();
		let obs_size = obs_size(self.ext);
		let sizes = [
			("obs", n * obs_size * 2),
			("value", n * SEATS * 4),
			("aux", n * SEATS * 4),
			("q", n * SEATS * 4),
			("game", n * 4),
			("nLegal", n * 2),
			("tokens", t * MAX_TOKENS),
			("policy", t * 4),
		];
		let mut offsets = [0usize; 8];
		let mut at = 0;
		for (i, (_, bytes)) in sizes.iter().enumerate() {
			offsets[i] = at;
			at += bytes.div_ceil(4) * 4;
		}
		let offs_json = sizes.iter().enumerate().map(|(i, (name, _))| format!("\"{name}\":{}", offsets[i])).collect::<Vec<_>>().join(",");
		let mut line = format!(
			"{{\"format\":\"{RECORD_FORMAT}\",\"obsHash\":\"{}\",\"obsSize\":{obs_size},\"obsBase\":\"{OBS_HASH}\",\"actionVersion\":{ACTION_VERSION},\"policySize\":{POLICY_SIZE},\"maxTokens\":{MAX_TOKENS},\"seats\":{SEATS},\"n\":{n},\"t\":{t},\"offsets\":{{{offs_json}}}}}",
			obs_hash(self.ext)
		);
		let pad = 7 - ((line.len() + 1 + 7) % 8);
		line.push_str(&" ".repeat(pad));
		line.push('\n');
		let mut out = Vec::with_capacity(line.len() + at);
		out.extend_from_slice(line.as_bytes());
		let base = out.len();
		out.resize(base + at, 0);
		let body = &mut out[base..];
		let mut j = 0;
		for (i, d) in self.done.iter().enumerate() {
			for (k, &x) in d.obs.iter().enumerate() {
				let o = offsets[0] + (i * obs_size + k) * 2;
				body[o..o + 2].copy_from_slice(&f32_to_f16(x).to_le_bytes());
			}
			for k in 0..SEATS {
				let o = offsets[1] + (i * SEATS + k) * 4;
				body[o..o + 4].copy_from_slice(&d.value[k].to_le_bytes());
				let o = offsets[2] + (i * SEATS + k) * 4;
				body[o..o + 4].copy_from_slice(&d.aux[k].to_le_bytes());
				let o = offsets[3] + (i * SEATS + k) * 4;
				body[o..o + 4].copy_from_slice(&d.q[k].to_le_bytes());
			}
			let o = offsets[4] + i * 4;
			body[o..o + 4].copy_from_slice(&d.game.to_le_bytes());
			let o = offsets[5] + i * 2;
			body[o..o + 2].copy_from_slice(&(d.policy.len() as u16).to_le_bytes());
			let o = offsets[6] + j * MAX_TOKENS;
			body[o..o + d.tokens.len()].copy_from_slice(&d.tokens);
			for (k, &p) in d.policy.iter().enumerate() {
				let o = offsets[7] + (j + k) * 4;
				body[o..o + 4].copy_from_slice(&p.to_le_bytes());
			}
			j += d.policy.len();
		}
		out
	}
}
