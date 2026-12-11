// Self-play games as resumable tasks (a port of playGame in engine/tools/selfplay.ts), the
// GPU inference client (engine/tools/gpu.ts protocol) and a deterministic fake network for
// parity tests against the TypeScript.

use crate::az::{to_evaluation, AzOpt, Evaluation, Next, Search, SearchInfo};
use crate::data::*;
use crate::game::{new_game, State, Step, MAX_P};
use crate::observation::{determinize, encode_into, obs_size};
use crate::records::{f32_to_f16, RecordWriter};
use crate::rng::{next_u32, seed_rng, Rng};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpStream;

// An az:... agent spec (same keys as engine/tools/agents.ts: w, sims, c, noise, noiseFrac, fpu, score).
pub struct Spec {
	pub w: String,
	pub opt: AzOpt,
}

pub fn parse_spec(spec: &str) -> Spec {
	let at = spec.find(':').unwrap_or_else(|| panic!("{spec}: expected az:..."));
	let name = &spec[..at];
	if name != "az" {
		panic!("{spec}: only az:... agents are supported by the Rust self-play");
	}
	let mut strs: HashMap<String, String> = HashMap::new();
	for kv in spec[at + 1..].split(',').filter(|x| !x.is_empty()) {
		let eq = kv.find('=').unwrap_or(kv.len());
		strs.insert(kv[..eq].to_string(), kv[(eq + 1).min(kv.len())..].to_string());
	}
	if strs.contains_key("bonus") || strs.contains_key("plan") {
		panic!("{spec}: bonus/plan are not supported");
	}
	let num = |k: &str, d: f64| strs.get(k).map(|v| v.parse::<f64>().unwrap_or_else(|_| panic!("{spec}: bad {k}"))).unwrap_or(d);
	let d = AzOpt::default();
	Spec {
		w: strs.get("w").cloned().unwrap_or_else(|| panic!("{spec}: missing w=<weights.json>")),
		opt: AzOpt {
			sims: num("sims", d.sims as f64) as usize,
			c: num("c", d.c),
			noise_alpha: num("noise", d.noise_alpha),
			noise_frac: num("noiseFrac", d.noise_frac),
			fpu: num("fpu", d.fpu),
			score: num("score", d.score),
			src: num("src", 0.0) != 0.0,
		},
	}
}

#[derive(Clone, Copy, Debug)]
pub struct Player {
	pub net: usize,
	pub opt: AzOpt,
}

#[derive(Clone, Debug)]
pub struct Job {
	pub chunk: usize,
	pub full_prob: f64,
	pub fast_record: f64,
	pub temp_moves: usize,
	pub players: usize,
	pub seed: i64,
	pub chunk_size: usize,
	pub league_prob: f64,
	pub league_seats: usize,
	pub league_weights: Option<Vec<f64>>,
	pub league_specs: Vec<String>,
}

pub struct Seats {
	pub full: Player,
	pub fast: Option<Player>,
	pub league: Vec<Player>,
	pub ext: u8,
}

pub struct GameStat {
	pub seed: i64,
	pub vp: Vec<i32>,
	pub shares: Vec<f64>,
	pub decisions: usize,
	pub samples: usize,
	pub value_samples: usize,
	pub ms: u128,
	pub league: Vec<(usize, String)>,
}

impl GameStat {
	pub fn to_json(&self) -> String {
		let vp = self.vp.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
		let shares = self.shares.iter().map(|x| js_num(*x)).collect::<Vec<_>>().join(",");
		let league = if self.league.is_empty() {
			String::new()
		} else {
			let kv = self.league.iter().map(|(q, s)| format!("\"{q}\":{}", json_str(s))).collect::<Vec<_>>().join(",");
			format!(",\"league\":{{{kv}}}")
		};
		format!(
			"{{\"seed\":{},\"vp\":[{vp}],\"shares\":[{shares}],\"decisions\":{},\"samples\":{},\"valueSamples\":{},\"ms\":{}{league}}}",
			self.seed, self.decisions, self.samples, self.value_samples, self.ms
		)
	}
}

pub fn json_str(s: &str) -> String {
	let mut o = String::from("\"");
	for ch in s.chars() {
		match ch {
			'"' => o.push_str("\\\""),
			'\\' => o.push_str("\\\\"),
			'\n' => o.push_str("\\n"),
			c => o.push(c),
		}
	}
	o.push('"');
	o
}

// A number as JSON.stringify writes it (shortest round-trip; integers without ".0").
pub fn js_num(x: f64) -> String {
	if x.is_finite() && x == x.trunc() && x.abs() < 1e21 {
		format!("{}", x as i64)
	} else {
		format!("{}", x)
	}
}

#[inline]
fn uniform(rng: &mut Rng) -> f64 {
	next_u32(rng) as f64 / 4294967296.0
}

fn sample_by_visits(steps: &[Step], visits: &[u32], rng: &mut Rng) -> Step {
	let total: f64 = visits.iter().map(|&v| v as f64).sum();
	let mut r = uniform(rng) * total;
	for i in 0..steps.len() {
		r -= visits[i] as f64;
		if r < 0.0 {
			return steps[i];
		}
	}
	let mut last = 0;
	for (i, &v) in visits.iter().enumerate() {
		if v > 0 {
			last = i;
		}
	}
	steps[last]
}

fn league_index(job: &Job, u: f64) -> usize {
	match &job.league_weights {
		None => (u * job.league_specs.len() as f64).floor() as usize,
		Some(w) => {
			let mut r = u * w.iter().sum::<f64>();
			for (i, &x) in w.iter().enumerate() {
				r -= x;
				if r < 0.0 {
					return i;
				}
			}
			w.len() - 1
		}
	}
}

// Source choice (agent option src=1): the outcomes of a chosen step over its legal resource
// sources, each evaluated by the actor's own network; the best utility wins (value + score x
// margin, as in the search), the canonical outcome on ties. An outcome where another player moves
// next is evaluated on a copy determinized for the actor (hidden cards redrawn, the same draw for
// every outcome), as the search does inside its tree. Same rule as the in-browser player.
pub struct SourcePick {
	outs: Vec<State>,
	evals: Vec<State>,
	util: Vec<f64>,
	actor: usize,
	score: f64,
}

impl SourcePick {
	// None when the step has only one outcome
	pub fn start(s: &State, step: Step, score: f64) -> Option<SourcePick> {
		let mut outs = Vec::new();
		s.source_outcomes(step, &mut outs);
		if outs.len() < 2 {
			return None;
		}
		let actor = s.to_move();
		let evals = outs
			.iter()
			.map(|o| if !o.over && o.to_move() != actor { determinize(o, actor, &mut seed_rng(s.rng[0])) } else { *o })
			.collect();
		let mut p = SourcePick { outs, evals, util: Vec::new(), actor, score };
		p.fill_terminal();
		Some(p)
	}

	fn fill_terminal(&mut self) {
		while let Some(o) = self.outs.get(self.util.len()) {
			let Some(r) = o.result.as_ref().filter(|_| o.over) else { break };
			let n = o.num_players;
			let mean = r.vp[..n].iter().map(|&x| x as f64).sum::<f64>() / n as f64;
			let a = self.actor;
			self.util.push(r.shares[a] + self.score * (r.vp[a] as f64 - mean) / 20.0);
		}
	}

	// the next outcome to evaluate, None when all are scored
	pub fn request(&self) -> Option<&State> {
		self.evals.get(self.util.len())
	}

	pub fn resume(&mut self, ev: &Evaluation) {
		let a = self.actor;
		self.util.push(ev.value[a] + self.score * ev.aux[a]);
		self.fill_terminal();
	}

	pub fn best(&self) -> State {
		let mut b = 0;
		for i in 1..self.util.len() {
			if self.util[i] > self.util[b] {
				b = i;
			}
		}
		self.outs[b]
	}
}

enum Kind {
	League,
	Main { record: bool, me: usize },
}

pub enum TaskNext {
	// evaluate `GameTask::request()` with network `net`
	Need { net: usize },
	Done,
}

// A main-network decision as it was searched (value diagnostics, bin/valuediag.rs).
#[derive(Clone)]
pub struct Snap {
	pub s: State,
	pub me: usize,
	pub decisions: usize,
	pub full: bool,
	pub root_value: [f64; MAX_P],
	pub net_value: [f64; MAX_P],
	pub net_aux: [f64; MAX_P],
}

pub struct GameTask {
	// Some: keep a Snap of every main-network decision (value diagnostics only)
	pub snaps: Option<Vec<Snap>>,
	job: Job,
	pub g: usize,
	pub seed: i64,
	s: State,
	rng: Rng,
	vrng: Rng,
	pub writer: RecordWriter,
	decisions: usize,
	value_samples: usize,
	seat_agent: [i32; MAX_P],
	t0: std::time::Instant,
	current: Option<(Search, Kind, Player)>,
	// src=1: the outcomes of a chosen step being scored (network index)
	pick: Option<(SourcePick, usize)>,
	pub stat: Option<GameStat>,
}

impl GameTask {
	pub fn new(job: &Job, seats: &Seats, g: usize) -> GameTask {
		let seed = job.seed * 1_000_000 + (job.chunk * job.chunk_size + g) as i64;
		let mut rng = seed_rng((seed * 13 + 5) as u32);
		let vrng = seed_rng((seed * 17 + 3) as u32);
		let s = new_game(job.players, seed as u32);
		let mut seat_agent = [-1i32; MAX_P];
		if !seats.league.is_empty() && uniform(&mut rng) < job.league_prob {
			let mut free: Vec<usize> = (0..job.players).collect();
			let k = if job.league_seats > 0 {
				job.league_seats.min(job.players - 1)
			} else if uniform(&mut rng) < 0.5 {
				1
			} else {
				2
			};
			for _ in 0..k {
				let i = (uniform(&mut rng) * free.len() as f64).floor() as usize;
				let q = free.remove(i);
				seat_agent[q] = league_index(job, uniform(&mut rng)) as i32;
			}
		}
		GameTask {
			snaps: None,
			job: job.clone(),
			g,
			seed,
			s,
			rng,
			vrng,
			writer: RecordWriter::new(seats.ext),
			decisions: 0,
			value_samples: 0,
			seat_agent,
			t0: std::time::Instant::now(),
			current: None,
			pick: None,
			stat: None,
		}
	}

	// A game that continues from `s` (main network in every seat, `decisions` already made, so
	// the temperature moves carry on where they were). Value diagnostics only.
	pub fn from_state(job: &Job, seats: &Seats, g: usize, seed: i64, s: State, decisions: usize) -> GameTask {
		GameTask {
			snaps: None,
			job: job.clone(),
			g,
			seed,
			s,
			rng: seed_rng((seed * 13 + 5) as u32),
			vrng: seed_rng((seed * 17 + 3) as u32),
			writer: RecordWriter::new(seats.ext),
			decisions,
			value_samples: 0,
			seat_agent: [-1i32; MAX_P],
			t0: std::time::Instant::now(),
			current: None,
			pick: None,
			stat: None,
		}
	}

	pub fn request(&self) -> &State {
		if let Some((sp, _)) = &self.pick {
			return sp.request().expect("no pending source request");
		}
		self.current.as_ref().expect("no pending request").0.request()
	}

	// Applies a chosen step. With src=1 a step with several resource-source outcomes first has
	// them scored (self.pick; advance then returns Need).
	fn play(&mut self, step: Step, player: Player) {
		if player.opt.src {
			if let Some(sp) = SourcePick::start(&self.s, step, player.opt.score) {
				if sp.request().is_some() {
					self.pick = Some((sp, player.net));
				} else {
					self.s = sp.best();
				}
				return;
			}
		}
		self.s.apply_step(step);
	}

	fn handle(&mut self, info: SearchInfo, kind: Kind, player: Player) {
		match kind {
			Kind::League => {
				self.play(info.step, player);
				self.decisions += 1;
			}
			Kind::Main { record, me } => {
				if let (Some(snaps), Some(rv), Some((nv, na))) = (self.snaps.as_mut(), info.root_value, info.root_net) {
					snaps.push(Snap { s: self.s, me, decisions: self.decisions, full: record, root_value: rv, net_value: nv, net_aux: na });
				}
				if record {
					crate::prof!(9, self.writer.add(&self.s, me, &info.steps, &info.visits, info.root_value.as_ref()));
				} else if self.job.fast_record > 0.0 && uniform(&mut self.vrng) < self.job.fast_record {
					crate::prof!(9, self.writer.add_value_only(&self.s, me, info.root_value.as_ref()));
					self.value_samples += 1;
				}
				let step = if self.decisions < self.job.temp_moves { sample_by_visits(&info.steps, &info.visits, &mut self.rng) } else { info.step };
				self.play(step, player);
				self.decisions += 1;
			}
		}
	}

	// Runs the game until it needs an evaluation (resumed with `ev`) or is over.
	pub fn advance(&mut self, seats: &Seats, ev: Option<Evaluation>) -> TaskNext {
		if let Some(ev) = ev {
			if let Some((mut sp, net)) = self.pick.take() {
				sp.resume(&ev);
				if sp.request().is_some() {
					self.pick = Some((sp, net));
					return TaskNext::Need { net };
				}
				self.s = sp.best();
			} else {
				let (mut search, kind, player) = self.current.take().expect("unexpected evaluation");
				match search.resume(&mut self.rng, ev) {
					Next::Need => {
						self.current = Some((search, kind, player));
						return TaskNext::Need { net: player.net };
					}
					Next::Done(info) => self.handle(info, kind, player),
				}
			}
		}
		let mut legal = Vec::with_capacity(128);
		loop {
			if let Some((_, net)) = &self.pick {
				return TaskNext::Need { net: *net };
			}
			if self.s.over {
				let before = 0;
				self.writer.finish_game(&self.s, self.seed);
				let r = self.s.result.as_ref().unwrap();
				let n = self.s.num_players;
				let league = (0..n)
					.filter(|&q| self.seat_agent[q] >= 0)
					.map(|q| (q, self.job.league_specs[self.seat_agent[q] as usize].clone()))
					.collect();
				self.stat = Some(GameStat {
					seed: self.seed,
					vp: r.vp[..n].to_vec(),
					shares: r.shares[..n].to_vec(),
					decisions: self.decisions,
					samples: self.writer.samples() - before,
					value_samples: self.value_samples,
					ms: self.t0.elapsed().as_millis(),
					league,
				});
				return TaskNext::Done;
			}
			crate::prof!(10, self.s.legal_steps_into(&mut legal));
			if legal.len() == 1 {
				let me = self.s.to_move();
				let player = if self.seat_agent[me] >= 0 { seats.league[self.seat_agent[me] as usize] } else { seats.full };
				self.play(legal[0], player);
				continue;
			}
			let me = self.s.to_move();
			let (player, kind) = if self.seat_agent[me] >= 0 {
				(seats.league[self.seat_agent[me] as usize], Kind::League)
			} else {
				let record = seats.fast.is_none() || uniform(&mut self.rng) < self.job.full_prob;
				(if record { seats.full } else { seats.fast.unwrap() }, Kind::Main { record, me })
			};
			let (search, next) = crate::prof!(11, Search::start(&self.s, player.opt));
			match next {
				Next::Need => {
					self.current = Some((search, kind, player));
					return TaskNext::Need { net: player.net };
				}
				Next::Done(info) => self.handle(info, kind, player),
			}
		}
	}
}

// ---------------------------------------------------------------------------
// Evaluators
// ---------------------------------------------------------------------------

// Deterministic stand-in for a network (parity tests): hashes the observation's f32 bits.
// engine/tools/rs-selfplay-ref.ts computes the same numbers.
pub fn fake_eval(s: &State, ext: u8) -> Evaluation {
	let mut obs = vec![0f32; obs_size(ext)];
	let me = s.to_move();
	encode_into(s, me, ext, &mut obs);
	let mut h: u32 = 2166136261;
	for x in &obs {
		h ^= x.to_bits();
		h = h.wrapping_mul(16777619);
	}
	let mix = |i: u32, salt: u32| -> u32 {
		let mut x = h ^ i.wrapping_mul(2654435761) ^ salt;
		x ^= x >> 15;
		x = x.wrapping_mul(2246822507);
		x ^= x >> 13;
		x
	};
	let policy: Vec<f32> = (0..POLICY_SIZE as u32).map(|i| ((mix(i, 0) % 1000) as f64 / 250.0 - 2.0) as f32).collect();
	let value: Vec<f32> = (0..4u32).map(|k| ((mix(k, 0x9e3779b9) % 1000) as f64 / 500.0 - 1.0) as f32).collect();
	let aux: Vec<f32> = (0..4u32).map(|k| ((mix(k, 0x85ebca6b) % 1000) as f64 / 1000.0 - 0.5) as f32).collect();
	to_evaluation(&policy, &value, me, s.num_players, &aux)
}

pub struct GpuClient {
	sock: TcpStream,
	// observation layout level per network (from its input size)
	pub ext: Vec<u8>,
	buf: Vec<u8>,
}

impl GpuClient {
	pub fn open(port: u16, nets: &[String]) -> std::io::Result<GpuClient> {
		let sock = TcpStream::connect(("127.0.0.1", port))?;
		sock.set_nodelay(true)?;
		let mut c = GpuClient { sock, ext: Vec::new(), buf: Vec::new() };
		let hello = format!("{{\"nets\":[{}]}}", nets.iter().map(|n| json_str(n)).collect::<Vec<_>>().join(","));
		c.send_frame(hello.as_bytes())?;
		let answer = c.recv_frame()?;
		let text = String::from_utf8_lossy(&answer).to_string();
		if !text.contains("\"ok\": true") && !text.contains("\"ok\":true") {
			return Err(std::io::Error::other(format!("inference server refused the networks: {text}")));
		}
		// "inputSizes": [1497, ...]
		let sizes: Vec<usize> = text
			.split("\"inputSizes\"")
			.nth(1)
			.and_then(|r| r.split('[').nth(1))
			.and_then(|r| r.split(']').next())
			.map(|r| r.split(',').filter_map(|x| x.trim().parse().ok()).collect())
			.unwrap_or_default();
		c.ext = nets.iter().enumerate().map(|(i, _)| match sizes.get(i) { Some(&x) if x == OBS_BEER_SIZE => 2, Some(&x) if x == OBS_EXT_SIZE => 1, _ => 0 }).collect();
		Ok(c)
	}

	fn send_frame(&mut self, payload: &[u8]) -> std::io::Result<()> {
		let mut v = Vec::with_capacity(4 + payload.len());
		v.extend_from_slice(&(payload.len() as u32).to_le_bytes());
		v.extend_from_slice(payload);
		self.sock.write_all(&v)
	}

	fn recv_frame(&mut self) -> std::io::Result<Vec<u8>> {
		let mut head = [0u8; 4];
		self.sock.read_exact(&mut head)?;
		let n = u32::from_le_bytes(head) as usize;
		let mut v = vec![0u8; n];
		self.sock.read_exact(&mut v)?;
		Ok(v)
	}

	// Sends one evaluate request for these states (all for network `net`).
	pub fn send(&mut self, net: usize, states: &[&State]) -> std::io::Result<()> {
		let ext = self.ext[net];
		let size = obs_size(ext);
		let count = states.len();
		self.buf.clear();
		self.buf.extend_from_slice(&((8 + count * size * 2) as u32).to_le_bytes());
		self.buf.extend_from_slice(&(net as u32).to_le_bytes());
		self.buf.extend_from_slice(&(count as u32).to_le_bytes());
		let mut obs = vec![0f32; size];
		for s in states {
			encode_into(s, s.to_move(), ext, &mut obs);
			for &x in &obs {
				self.buf.extend_from_slice(&f32_to_f16(x).to_le_bytes());
			}
		}
		let buf = std::mem::take(&mut self.buf);
		let r = self.sock.write_all(&buf);
		self.buf = buf;
		r
	}

	// Receives the answer to the oldest request: one Evaluation per state.
	pub fn recv(&mut self, states: &[&State]) -> std::io::Result<Vec<Evaluation>> {
		let frame = self.recv_frame()?;
		let count = u32::from_le_bytes(frame[0..4].try_into().unwrap()) as usize;
		let bytes = &frame[4..];
		if count != states.len() || bytes.len() != count * (POLICY_SIZE + 8) * 4 {
			return Err(std::io::Error::other("bad answer from the inference server"));
		}
		let f = |i: usize| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
		let mut out = Vec::with_capacity(count);
		let mut policy = vec![0f32; POLICY_SIZE];
		for (k, s) in states.iter().enumerate() {
			for i in 0..POLICY_SIZE {
				policy[i] = f(k * POLICY_SIZE + i);
			}
			let vbase = count * POLICY_SIZE + k * 4;
			let abase = count * (POLICY_SIZE + 4) + k * 4;
			let value = [f(vbase), f(vbase + 1), f(vbase + 2), f(vbase + 3)];
			let aux = [f(abase), f(abase + 1), f(abase + 2), f(abase + 3)];
			out.push(to_evaluation(&policy, &value, s.to_move(), s.num_players, &aux));
		}
		Ok(out)
	}
}
