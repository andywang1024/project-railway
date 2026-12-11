// Arena games as resumable tasks, a port of playGame in engine/tools/arena.ts (candidate seat
// rotated every game, every seat's own random stream, the search's choice), plus per-seat
// beer statistics: second rail links, sales and goods left unsold at the end; plus the canal
// carry-over: level-1 tiles removed at the era change, tiles that survived into rail and the VP
// those surviving canal tiles scored again at the end of the rail era.

use crate::az::{Evaluation, Next, Search};
use crate::data::NUM_SLOTS;
use crate::game::{is_sellable, new_game, tile_level, State, Step, Tile, CANAL, MAX_P, RAIL};
use crate::rng::{seed_rng, Rng};
use crate::selfplay::{js_num, Player, SourcePick};

pub struct ArenaRecord {
	pub seed: i64,
	pub seat: usize,
	pub shares: Vec<f64>,
	pub vp: Vec<i32>,
	pub steps: usize,
	pub decisions: usize,
	// per seat
	pub doubles: [u32; MAX_P],
	pub sells: [u32; MAX_P],
	pub unsold: [u32; MAX_P],
	pub lost1: [u32; MAX_P],
	pub carry: [u32; MAX_P],
	pub carry_vp: [u32; MAX_P],
	pub ms: u128,
}

impl ArenaRecord {
	pub fn to_json(&self) -> String {
		let a = |v: &[u32]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
		let n = self.vp.len();
		format!(
			"{{\"seed\":{},\"seat\":{},\"shares\":[{}],\"vp\":[{}],\"steps\":{},\"decisions\":{},\"doubles\":[{}],\"sells\":[{}],\"unsold\":[{}],\"lost1\":[{}],\"carry\":[{}],\"carryVp\":[{}],\"ms\":{}}}",
			self.seed,
			self.seat,
			self.shares.iter().map(|x| js_num(*x)).collect::<Vec<_>>().join(","),
			self.vp.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","),
			self.steps,
			self.decisions,
			a(&self.doubles[..n]),
			a(&self.sells[..n]),
			a(&self.unsold[..n]),
			a(&self.lost1[..n]),
			a(&self.carry[..n]),
			a(&self.carry_vp[..n]),
			self.ms
		)
	}
}

pub enum ArenaNext {
	Need { net: usize },
	Done,
}

pub struct ArenaTask {
	pub index: usize,
	seed: i64,
	seat: usize,
	players: [Player; MAX_P],
	rngs: [Rng; MAX_P],
	s: State,
	steps: usize,
	decisions: usize,
	doubles: [u32; MAX_P],
	sells: [u32; MAX_P],
	lost1: [u32; MAX_P],
	canal_end: Option<[Option<Tile>; NUM_SLOTS]>,
	current: Option<(Search, usize)>,
	// src=1: the outcomes of a chosen step being scored (seat, canal tiles before the step)
	pick: Option<(SourcePick, usize, Option<[Option<Tile>; NUM_SLOTS]>)>,
	t0: std::time::Instant,
	pub record: Option<ArenaRecord>,
}

impl ArenaTask {
	// candidate in seat index % players; opponents fill the other seats in order
	pub fn new(seed0: i64, index: usize, n: usize, candidate: Player, opponents: &[Player]) -> ArenaTask {
		let seed = seed0 * 1_000_000 + index as i64;
		let seat = index % n;
		let mut players = [candidate; MAX_P];
		let mut rngs = [[0u32; 4]; MAX_P];
		for q in 0..n {
			players[q] = if q == seat { candidate } else { opponents[(q - if q > seat { 1 } else { 0 }) % opponents.len()] };
			rngs[q] = seed_rng((seed * 7 + q as i64 + 1) as u32);
		}
		ArenaTask {
			index,
			seed,
			seat,
			players,
			rngs,
			s: new_game(n, seed as u32),
			steps: 0,
			decisions: 0,
			doubles: [0; MAX_P],
			sells: [0; MAX_P],
			lost1: [0; MAX_P],
			canal_end: None,
			current: None,
			pick: None,
			t0: std::time::Instant::now(),
			record: None,
		}
	}

	pub fn request(&self) -> &State {
		if let Some((sp, _, _)) = &self.pick {
			return sp.request().expect("no pending source request");
		}
		self.current.as_ref().expect("no pending request").0.request()
	}

	fn apply(&mut self, p: usize, st: Step) {
		match st {
			Step::Link2 { .. } => self.doubles[p] += 1,
			Step::Sell { .. } | Step::Sell2 { .. } => self.sells[p] += 1,
			_ => {}
		}
		let pre = if self.s.era == CANAL { Some(self.s.slots) } else { None };
		if self.players[p].opt.src {
			if let Some(sp) = SourcePick::start(&self.s, st, self.players[p].opt.score) {
				if sp.request().is_some() {
					self.pick = Some((sp, p, pre));
				} else {
					self.s = sp.best();
					self.after(pre);
				}
				return;
			}
		}
		self.s.apply_step(st);
		self.after(pre);
	}

	fn after(&mut self, pre: Option<[Option<Tile>; NUM_SLOTS]>) {
		if let Some(pre) = pre {
			if self.s.era == RAIL && !self.s.over {
				for t in pre.iter().flatten() {
					if t.level == 1 {
						self.lost1[t.owner as usize] += 1;
					}
				}
				self.canal_end = Some(self.s.slots);
			}
		}
		self.steps += 1;
		assert!(self.steps <= 4000, "game {} too long", self.seed);
	}

	pub fn advance(&mut self, ev: Option<Evaluation>) -> ArenaNext {
		if let Some(ev) = ev {
			if let Some((mut sp, p, pre)) = self.pick.take() {
				sp.resume(&ev);
				if sp.request().is_some() {
					self.pick = Some((sp, p, pre));
					return ArenaNext::Need { net: self.players[p].net };
				}
				self.s = sp.best();
				self.after(pre);
			} else {
				let (mut search, p) = self.current.take().expect("unexpected evaluation");
				match search.resume(&mut self.rngs[p], ev) {
					Next::Need => {
						let net = self.players[p].net;
						self.current = Some((search, p));
						return ArenaNext::Need { net };
					}
					Next::Done(info) => self.apply(p, info.step),
				}
			}
		}
		let mut legal = Vec::with_capacity(128);
		loop {
			if let Some((_, p, _)) = &self.pick {
				return ArenaNext::Need { net: self.players[*p].net };
			}
			if self.s.over {
				let r = self.s.result.as_ref().unwrap();
				let n = self.s.num_players;
				let mut unsold = [0u32; MAX_P];
				for t in self.s.slots.iter().flatten() {
					if !t.flipped && is_sellable(t.ty as usize) {
						unsold[t.owner as usize] += 1;
					}
				}
				let (mut carry, mut carry_vp) = ([0u32; MAX_P], [0u32; MAX_P]);
				if let Some(ce) = &self.canal_end {
					for (si, c) in ce.iter().enumerate() {
						if let Some(c) = c {
							carry[c.owner as usize] += 1;
							if let Some(t) = &self.s.slots[si] {
								if t.flipped && (t.owner, t.ty, t.level) == (c.owner, c.ty, c.level) {
									carry_vp[t.owner as usize] += tile_level(t).vp as u32;
								}
							}
						}
					}
				}
				self.record = Some(ArenaRecord {
					seed: self.seed,
					seat: self.seat,
					shares: r.shares[..n].to_vec(),
					vp: r.vp[..n].to_vec(),
					steps: self.steps,
					decisions: self.decisions,
					doubles: self.doubles,
					sells: self.sells,
					unsold,
					lost1: self.lost1,
					carry,
					carry_vp,
					ms: self.t0.elapsed().as_millis(),
				});
				return ArenaNext::Done;
			}
			self.s.legal_steps_into(&mut legal);
			let p = self.s.to_move();
			if legal.len() == 1 {
				self.apply(p, legal[0]);
				continue;
			}
			if p == self.seat {
				self.decisions += 1;
			}
			let (search, next) = Search::start(&self.s, self.players[p].opt);
			match next {
				Next::Need => {
					let net = self.players[p].net;
					self.current = Some((search, p));
					return ArenaNext::Need { net };
				}
				Next::Done(info) => self.apply(p, info.step),
			}
		}
	}
}
