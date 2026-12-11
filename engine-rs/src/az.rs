// AlphaZero-style information-set search, a port of engine/src/ai/az.ts, written as a
// resumable state machine: it hands out the states it needs evaluated (root, then one leaf
// per simulation) and is resumed with their evaluations, so a driver can evaluate the
// leaves of many searches in one batch. Same random-number use and arithmetic order as the
// TypeScript, and Math.exp is the fdlibm exp V8 uses, so results are bit-identical given the
// same evaluations (except the Dirichlet root noise, which uses Rust's ln/cos/pow).

use crate::data::POLICY_SIZE;
use crate::encoding::flat_tokens;
use crate::game::{State, Step, MAX_P};
use crate::observation::determinize;
use crate::rng::{uniform_half, Rng};

#[derive(Clone, Copy, Debug)]
pub struct AzOpt {
	pub sims: usize,
	pub c: f64,
	pub noise_alpha: f64,
	pub noise_frac: f64,
	pub fpu: f64,
	pub score: f64,
	// pick resource sources by the value head after the search (src=1; selfplay.rs / arena.rs)
	pub src: bool,
}

impl Default for AzOpt {
	fn default() -> Self {
		AzOpt { sims: 200, c: 1.25, noise_alpha: 0.0, noise_frac: 0.25, fpu: 0.1, score: 0.0, src: false }
	}
}

// A network evaluation in absolute seats (toEvaluation in az.ts).
#[derive(Clone)]
pub struct Evaluation {
	pub policy: Box<[f32; POLICY_SIZE]>,
	pub value: [f64; MAX_P],
	pub aux: [f64; MAX_P],
}

// Softmax of the value logits for the first `n` seats, rotated so seat `me` is index 0 of the
// network's output.
pub fn to_evaluation(policy: &[f32], value_logits: &[f32], me: usize, n: usize, aux_out: &[f32]) -> Evaluation {
	let mut max = f64::NEG_INFINITY;
	for k in 0..n {
		max = max.max(value_logits[k] as f64);
	}
	let mut e = [0f64; MAX_P];
	for k in 0..n {
		e[k] = exp(value_logits[k] as f64 - max);
	}
	let mut z = 0f64;
	for k in 0..n {
		z += e[k];
	}
	let mut value = [0f64; MAX_P];
	let mut aux = [0f64; MAX_P];
	for k in 0..n {
		value[(me + k) % n] = e[k] / z;
		aux[(me + k) % n] = aux_out[k] as f64;
	}
	let mut p = Box::new([0f32; POLICY_SIZE]);
	p.copy_from_slice(&policy[..POLICY_SIZE]);
	Evaluation { policy: p, value, aux }
}

pub struct SearchInfo {
	pub steps: Vec<Step>,
	pub visits: Vec<u32>,
	pub step: Step,
	pub root_value: Option<[f64; MAX_P]>,
	// the network's own value and margin outputs at the root (absolute seats), before search
	pub root_net: Option<([f64; MAX_P], [f64; MAX_P])>,
}

const NONE: u32 = u32::MAX;

struct Edge {
	// the step's tokens packed into one u32 (identifies the step up to interchangeable cards,
	// like stepKey in the TypeScript)
	key: u32,
	logit: f64,
	n: u32,
	w: [f64; MAX_P],
	a: [f64; MAX_P],
	child: u32,
}

struct Node {
	n: u32,
	policy: Box<[f32; POLICY_SIZE]>,
	value: [f64; MAX_P],
	aux: [f64; MAX_P],
	edges: Vec<Edge>,
	// open-addressing table: edge index + 1 by key hash (0 = empty), power-of-two size
	table: Vec<u32>,
}

impl Node {
	fn new(ev: Evaluation) -> Node {
		Node { n: 0, policy: ev.policy, value: ev.value, aux: ev.aux, edges: Vec::new(), table: Vec::new() }
	}

	#[inline]
	fn slot_of(&self, key: u32) -> (usize, bool) {
		let mask = self.table.len() - 1;
		let mut i = (key.wrapping_mul(0x9E37_79B1) >> 7) as usize & mask;
		loop {
			let e = self.table[i];
			if e == 0 {
				return (i, false);
			}
			if self.edges[(e - 1) as usize].key == key {
				return (i, true);
			}
			i = (i + 1) & mask;
		}
	}

	fn grow(&mut self) {
		let cap = (self.table.len() * 2).max(64);
		self.table = vec![0; cap];
		for (ei, e) in self.edges.iter().enumerate() {
			let mut i = (e.key.wrapping_mul(0x9E37_79B1) >> 7) as usize & (cap - 1);
			while self.table[i] != 0 {
				i = (i + 1) & (cap - 1);
			}
			self.table[i] = ei as u32 + 1;
		}
	}

	// The edges for the steps legal in this redraw, aligned with `steps` (created on first sight).
	fn legal_edges(&mut self, steps: &[Step], out: &mut Vec<u32>) {
		out.clear();
		if self.edges.is_empty() {
			self.edges.reserve(steps.len());
		}
		if (self.edges.len() + steps.len()) * 2 > self.table.len() {
			self.grow();
			while (self.edges.len() + steps.len()) * 2 > self.table.len() {
				self.grow();
			}
		}
		for st in steps {
			let (t, n) = flat_tokens(st);
			let mut key = 0u32;
			for j in 0..4 {
				key |= (if j < n { t[j] as u32 } else { 255 }) << (8 * j);
			}
			let (slot, found) = self.slot_of(key);
			let idx = if found {
				self.table[slot] - 1
			} else {
				let mut logit = 0f64;
				for &f in &t[..n] {
					logit += self.policy[f as usize] as f64;
				}
				let e = self.edges.len() as u32;
				self.edges.push(Edge { key, logit, n: 0, w: [0.0; MAX_P], a: [0.0; MAX_P], child: NONE });
				self.table[slot] = e + 1;
				e
			};
			out.push(idx);
		}
	}
}

fn priors(node: &Node, edges: &[u32], out: &mut Vec<f64>) {
	let mut max = f64::NEG_INFINITY;
	for &e in edges {
		max = max.max(node.edges[e as usize].logit);
	}
	out.clear();
	for &e in edges {
		out.push(exp(node.edges[e as usize].logit - max));
	}
	let mut z = 0f64;
	for &p in out.iter() {
		z += p;
	}
	for p in out.iter_mut() {
		*p /= z;
	}
}

fn select(node: &Node, edges: &[u32], prior: &[f64], mover: usize, opt: &AzOpt) -> usize {
	let mut visited_n = 0u32;
	let mut visited_w = 0f64;
	let mut total = 0u32;
	for &ei in edges {
		let e = &node.edges[ei as usize];
		total += e.n;
		if e.n > 0 {
			visited_n += e.n;
			visited_w += e.w[mover] + opt.score * e.a[mover];
		}
	}
	let own = node.value[mover] + opt.score * node.aux[mover];
	let fpu = (if visited_n > 0 { visited_w / visited_n as f64 } else { own }) - opt.fpu;
	let sqrt_total = ((total + 1) as f64).sqrt();
	let mut best = 0;
	let mut best_score = f64::NEG_INFINITY;
	for (i, &ei) in edges.iter().enumerate() {
		let e = &node.edges[ei as usize];
		let q = if e.n > 0 { (e.w[mover] + opt.score * e.a[mover]) / e.n as f64 } else { fpu };
		let score = q + (opt.c * prior[i] * sqrt_total) / (1 + e.n) as f64;
		if score > best_score {
			best_score = score;
			best = i;
		}
	}
	best
}

fn normal(rng: &mut Rng) -> f64 {
	let u1 = uniform_half(rng);
	let a = (-2.0 * u1.ln()).sqrt();
	let u2 = uniform_half(rng);
	a * (2.0 * std::f64::consts::PI * u2).cos()
}

// Marsaglia-Tsang; for shape < 1 boost with U^(1/shape).
fn gamma(rng: &mut Rng, shape: f64) -> f64 {
	if shape < 1.0 {
		let g = gamma(rng, shape + 1.0);
		return g * uniform_half(rng).powf(1.0 / shape);
	}
	let d = shape - 1.0 / 3.0;
	let c = 1.0 / (9.0 * d).sqrt();
	loop {
		let x = normal(rng);
		let v = (1.0 + c * x).powi(3);
		if v > 0.0 && uniform_half(rng).ln() < 0.5 * x * x + d - d * v + d * v.ln() {
			return d * v;
		}
	}
}

pub enum Next {
	// evaluate `Search::request()` and resume with the result
	Need,
	Done(SearchInfo),
}

enum Phase {
	Root,
	Leaf { node: u32, edge: u32 },
	Finished,
}

pub struct Search {
	pub opt: AzOpt,
	me: usize,
	seats: usize,
	s: State,
	d: State,
	nodes: Vec<Node>,
	root_steps: Vec<Step>,
	root_edges: Vec<u32>,
	root_prior: Vec<f64>,
	sim: usize,
	phase: Phase,
	path: Vec<(u32, u32)>,
	steps_buf: Vec<Step>,
	edges_buf: Vec<u32>,
	prior_buf: Vec<f64>,
}

impl Search {
	// Starts a search of `s`; Next::Need asks for the root evaluation.
	pub fn start(s: &State, opt: AzOpt) -> (Search, Next) {
		let root_steps = s.legal_steps();
		let mut search = Search {
			opt,
			me: s.to_move(),
			seats: s.num_players,
			s: *s,
			d: *s,
			nodes: Vec::with_capacity(opt.sims + 1),
			root_steps,
			root_edges: Vec::new(),
			root_prior: Vec::new(),
			sim: 0,
			phase: Phase::Root,
			path: Vec::with_capacity(16),
			steps_buf: Vec::with_capacity(128),
			edges_buf: Vec::with_capacity(128),
			prior_buf: Vec::with_capacity(128),
		};
		if search.root_steps.len() == 1 {
			search.phase = Phase::Finished;
			let step = search.root_steps[0];
			let info = SearchInfo { steps: search.root_steps.clone(), visits: vec![1], step, root_value: None, root_net: None };
			return (search, Next::Done(info));
		}
		(search, Next::Need)
	}

	// The state to evaluate after Next::Need.
	pub fn request(&self) -> &State {
		match self.phase {
			Phase::Root => &self.s,
			_ => &self.d,
		}
	}

	pub fn resume(&mut self, rng: &mut Rng, ev: Evaluation) -> Next {
		match self.phase {
			Phase::Root => {
				let mut root = Node::new(ev);
				let mut edges = Vec::new();
				root.legal_edges(&self.root_steps, &mut edges);
				let mut prior = Vec::new();
				priors(&root, &edges, &mut prior);
				if self.opt.noise_alpha > 0.0 {
					let len = edges.len();
					let g: Vec<f64> = (0..len).map(|_| gamma(rng, self.opt.noise_alpha / len as f64)).collect();
					let mut z = 0f64;
					for &x in &g {
						z += x;
					}
					if z == 0.0 {
						z = 1.0;
					}
					for i in 0..len {
						prior[i] = (1.0 - self.opt.noise_frac) * prior[i] + (self.opt.noise_frac * g[i]) / z;
					}
				}
				self.nodes.push(root);
				self.root_edges = edges;
				self.root_prior = prior;
			}
			Phase::Leaf { node, edge } => {
				let child = crate::prof!(7, Node::new(ev));
				let value = child.value;
				let margin = child.aux;
				let ci = self.nodes.len() as u32;
				self.nodes.push(child);
				self.nodes[node as usize].edges[edge as usize].child = ci;
				self.backup(&value, &margin);
				self.sim += 1;
			}
			Phase::Finished => panic!("search already finished"),
		}
		self.run(rng)
	}

	fn backup(&mut self, value: &[f64; MAX_P], margin: &[f64; MAX_P]) {
		for &(ni, ei) in &self.path {
			let node = &mut self.nodes[ni as usize];
			node.n += 1;
			let e = &mut node.edges[ei as usize];
			e.n += 1;
			for q in 0..self.seats {
				e.w[q] += value[q];
				e.a[q] += margin[q];
			}
		}
	}

	fn run(&mut self, rng: &mut Rng) -> Next {
		while self.sim < self.opt.sims {
			self.d = crate::prof!(0, determinize(&self.s, self.me, rng));
			let mut node = 0u32;
			self.path.clear();
			loop {
				let is_root = node == 0;
				let mover = self.d.to_move();
				let i;
				let edge;
				if is_root {
					i = crate::prof!(4, select(&self.nodes[0], &self.root_edges, &self.root_prior, mover, &self.opt));
					edge = self.root_edges[i];
					self.path.push((0, edge));
					crate::prof!(5, self.d.apply_step(self.root_steps[i]));
				} else {
					crate::prof!(1, self.d.legal_steps_into(&mut self.steps_buf));
					let n = &mut self.nodes[node as usize];
					crate::prof!(2, n.legal_edges(&self.steps_buf, &mut self.edges_buf));
					crate::prof!(3, priors(n, &self.edges_buf, &mut self.prior_buf));
					i = crate::prof!(4, select(n, &self.edges_buf, &self.prior_buf, mover, &self.opt));
					edge = self.edges_buf[i];
					self.path.push((node, edge));
					let st = self.steps_buf[i];
					crate::prof!(5, self.d.apply_step(st));
				}
				if self.d.over {
					let r = self.d.result.as_ref().unwrap();
					let seats = self.seats;
					let mut mean = 0f64;
					for q in 0..seats {
						mean += r.vp[q] as f64;
					}
					mean /= seats as f64;
					let mut value = [0f64; MAX_P];
					let mut margin = [0f64; MAX_P];
					for q in 0..seats {
						value[q] = r.shares[q];
						margin[q] = (r.vp[q] as f64 - mean) / 20.0;
					}
					crate::prof!(6, self.backup(&value, &margin));
					self.sim += 1;
					break;
				}
				let child = self.nodes[node as usize].edges[edge as usize].child;
				if child != NONE {
					node = child;
					continue;
				}
				self.phase = Phase::Leaf { node, edge };
				return Next::Need;
			}
		}
		self.phase = Phase::Finished;
		Next::Done(self.info())
	}

	fn info(&self) -> SearchInfo {
		let root = &self.nodes[0];
		let mut best = 0;
		for (i, &ei) in self.root_edges.iter().enumerate() {
			let e = &root.edges[ei as usize];
			let b = &root.edges[self.root_edges[best] as usize];
			if e.n > b.n || (e.n == b.n && e.logit > b.logit) {
				best = i;
			}
		}
		let mut root_value = [0f64; MAX_P];
		for &ei in &self.root_edges {
			let e = &root.edges[ei as usize];
			for q in 0..self.seats {
				root_value[q] += e.w[q] / (root.n.max(1)) as f64;
			}
		}
		SearchInfo {
			steps: self.root_steps.clone(),
			visits: self.root_edges.iter().map(|&ei| root.edges[ei as usize].n).collect(),
			step: self.root_steps[best],
			root_value: Some(root_value),
			root_net: Some((root.value, root.aux)),
		}
	}
}

// ---------------------------------------------------------------------------
// fdlibm exp (FreeBSD msun e_exp.c), the implementation V8 uses for Math.exp.
// ---------------------------------------------------------------------------

const HALF: [f64; 2] = [0.5, -0.5];
const O_THRESHOLD: f64 = 7.09782712893383973096e+02;
const U_THRESHOLD: f64 = -7.45133219101941108420e+02;
const LN2_HI: [f64; 2] = [6.93147180369123816490e-01, -6.93147180369123816490e-01];
const LN2_LO: [f64; 2] = [1.90821492927058770002e-10, -1.90821492927058770002e-10];
const INVLN2: f64 = 1.44269504088896338700e+00;
const P1: f64 = 1.66666666666666019037e-01;
const P2: f64 = -2.77777777770155933842e-03;
const P3: f64 = 6.61375632143793436117e-05;
const P4: f64 = -1.65339022054652515390e-06;
const P5: f64 = 4.13813679705723846039e-08;
const TWOM1000: f64 = 9.33263618503218878990e-302;

pub fn exp(x0: f64) -> f64 {
	let mut x = x0;
	let bits = x.to_bits();
	let mut hx = (bits >> 32) as u32;
	let xsb = ((hx >> 31) & 1) as usize;
	hx &= 0x7fffffff;
	let mut hi = 0f64;
	let mut lo = 0f64;
	let mut k: i32 = 0;
	if hx >= 0x40862E42 {
		if hx >= 0x7ff00000 {
			let lx = bits as u32;
			if ((hx & 0xfffff) | lx) != 0 {
				return x + x;
			}
			return if xsb == 0 { x } else { 0.0 };
		}
		if x > O_THRESHOLD {
			return f64::INFINITY;
		}
		if x < U_THRESHOLD {
			return 0.0;
		}
	}
	if hx > 0x3fd62e42 {
		if hx < 0x3FF0A2B2 {
			hi = x - LN2_HI[xsb];
			lo = LN2_LO[xsb];
			k = 1 - xsb as i32 - xsb as i32;
		} else {
			k = (INVLN2 * x + HALF[xsb]) as i32;
			let t = k as f64;
			hi = x - t * LN2_HI[0];
			lo = t * LN2_LO[0];
		}
		x = hi - lo;
	} else if hx < 0x3e300000 {
		if 1.0e300 + x > 1.0 {
			return 1.0 + x;
		}
	} else {
		k = 0;
	}
	let t = x * x;
	let twopk = if k >= -1021 {
		f64::from_bits(((0x3ff00000u32 as i64 + ((k as i64) << 20)) as u64) << 32)
	} else {
		f64::from_bits(((0x3ff00000u32 as i64 + (((k + 1000) as i64) << 20)) as u64) << 32)
	};
	let c = x - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
	if k == 0 {
		return 1.0 - ((x * c) / (c - 2.0) - x);
	}
	let y = 1.0 - ((lo - (x * c) / (2.0 - c)) - hi);
	if k >= -1021 {
		if k == 1024 {
			return y * 2.0 * f64::from_bits(0x7FE0000000000000);
		}
		y * twopk
	} else {
		y * twopk * TWOM1000
	}
}
