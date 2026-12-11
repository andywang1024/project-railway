// Brass: Birmingham rules engine, a port of engine/src/game.ts (same rules, same iteration
// orders, same random-number use), for self-play only: legal steps never carry explicit
// resource sources (the canonical choice); `source_outcomes` / `apply_step_sources` apply a step
// with other legal sources (source choice, selfplay src=1). The state is a fixed-size
// Copy struct, so cloning is one memcpy.

use crate::data::*;
use crate::rng::{seed_rng, shuffle, Rng};
use std::cell::{Cell, RefCell};

// Explicit resource sources for one apply_step_sources call: every resource decision with more
// than one candidate tile (coal ties, iron, beer) takes the next pick and records its candidates.
// Active only inside the plan calls of apply_step (SRC_ON), never in legal-step generation.
struct SrcCursor {
	picks: Vec<u8>,
	k: usize,
	cands: Vec<Vec<u8>>,
	bad: bool,
}

thread_local! {
	static SRC: RefCell<Option<SrcCursor>> = const { RefCell::new(None) };
	static SRC_ON: Cell<bool> = const { Cell::new(false) };
}

// run a plan computation of apply_step with the installed pick list (if any)
fn src_scope<T>(f: impl FnOnce() -> T) -> T {
	if SRC.with(|c| c.borrow().is_none()) {
		return f();
	}
	SRC_ON.with(|x| x.set(true));
	let r = f();
	SRC_ON.with(|x| x.set(false));
	r
}

fn src_pick(candidates: &[usize], canonical: usize) -> usize {
	SRC.with(|c| {
		let mut c = c.borrow_mut();
		let cur = c.as_mut().unwrap();
		let k = cur.k;
		cur.k += 1;
		cur.cands.push(candidates.iter().map(|&x| x as u8).collect());
		match cur.picks.get(k) {
			Some(&pk) if candidates.contains(&(pk as usize)) => pk as usize,
			Some(_) => {
				cur.bad = true;
				canonical
			}
			None => canonical,
		}
	})
}

pub const CANAL: u8 = 0;
pub const RAIL: u8 = 1;
pub const COTTON: usize = 0;
pub const COAL: usize = 1;
pub const IRON: usize = 2;
pub const MANUFACTURER: usize = 3;
pub const POTTERY: usize = 4;
pub const BREWERY: usize = 5;
pub const NUM_INDUSTRIES: usize = 6;
pub const SELLABLE_MASK: i32 = (1 << COTTON) | (1 << MANUFACTURER) | (1 << POTTERY);
pub const BONUS_VP: i32 = 0;
pub const BONUS_DEVELOP: i32 = 1;
pub const BONUS_INCOME: i32 = 2;
pub const BONUS_MONEY: i32 = 3;
pub const CARD_LOC: i32 = 0;
pub const CARD_IND: i32 = 1;
pub const CARD_WILD_LOC: i32 = 2;
pub const CARD_WILD_IND: i32 = 3;
pub const WILD_PILE_SIZE: i32 = 4;
pub const START_MONEY: i32 = 17;
pub const START_INCOME_SPACE: i32 = 10;
pub const MAX_INCOME_SPACE: i32 = 99;
pub const LOAN_AMOUNT: i32 = 30;
pub const LOAN_LEVELS: i32 = 3;
pub const MIN_INCOME_LEVEL: i32 = -10;
pub const CANAL_COST: i32 = 3;
pub const RAIL_COST: i32 = 5;
pub const DOUBLE_RAIL_COST: i32 = 15;
pub const LINK_TILES: i32 = 14;
pub const HAND_SIZE: usize = 8;
pub const MAX_P: usize = 4;
pub const MARKET: i32 = -1;
const MAX_HAND: usize = 12;
const MAX_PILE: usize = 64;

// A small fixed-capacity list of u8 (hands, discards, the deck).
#[derive(Clone, Copy)]
pub struct List<const N: usize> {
	pub len: u8,
	pub v: [u8; N],
}

impl<const N: usize> List<N> {
	pub const fn new() -> Self {
		List { len: 0, v: [0; N] }
	}
	#[inline]
	pub fn as_slice(&self) -> &[u8] {
		&self.v[..self.len as usize]
	}
	#[inline]
	pub fn len(&self) -> usize {
		self.len as usize
	}
	#[inline]
	pub fn push(&mut self, x: u8) {
		self.v[self.len as usize] = x;
		self.len += 1;
	}
	#[inline]
	pub fn pop(&mut self) -> Option<u8> {
		if self.len == 0 {
			None
		} else {
			self.len -= 1;
			Some(self.v[self.len as usize])
		}
	}
	#[inline]
	pub fn contains(&self, x: u8) -> bool {
		self.as_slice().contains(&x)
	}
	pub fn remove_at(&mut self, i: usize) {
		let n = self.len as usize;
		self.v.copy_within(i + 1..n, i);
		self.len -= 1;
	}
	pub fn clear(&mut self) {
		self.len = 0;
	}
	pub fn set_from(&mut self, xs: &[u8]) {
		self.v[..xs.len()].copy_from_slice(xs);
		self.len = xs.len() as u8;
	}
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Tile {
	pub owner: u8,
	pub ty: u8,
	pub level: u8,
	pub flipped: bool,
	pub cubes: i8,
}

#[derive(Clone, Copy)]
pub struct Player {
	pub money: i32,
	pub income_space: i32,
	pub vp: i32,
	pub hand: List<MAX_HAND>,
	pub discard: List<MAX_PILE>,
	pub mat: [i32; NUM_INDUSTRIES],
	pub spent: i32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pending {
	None,
	Rail2,
	Dev2,
	Sell { free_dev: i32 },
	FreeDev { n: i32 },
}

#[derive(Clone, Copy, Debug, Default)]
pub struct EraScore {
	pub era: u8,
	pub link: [i32; MAX_P],
	pub industry: [i32; MAX_P],
}

#[derive(Clone, Copy, Debug)]
pub struct GameResult {
	pub vp: [i32; MAX_P],
	pub income_level: [i32; MAX_P],
	pub money: [i32; MAX_P],
	pub ranking: [u8; MAX_P],
	pub winners: [u8; MAX_P],
	pub num_winners: u8,
	pub shares: [f64; MAX_P],
}

#[derive(Clone, Copy)]
pub struct State {
	pub num_players: usize,
	pub rng: Rng,
	pub era: u8,
	pub round: i32,
	pub first_round: bool,
	pub order: [u8; MAX_P],
	pub turn_pos: usize,
	pub actions_done: i32,
	pub players: [Player; MAX_P],
	pub slots: [Option<Tile>; NUM_SLOTS],
	// owner per link, -1 = empty
	pub links: [i8; NUM_LINKS],
	pub coal_market: i32,
	pub iron_market: i32,
	pub merch_tiles: [i32; NUM_MERCHANT_SLOTS],
	pub merch_beer: [bool; NUM_MERCHANT_SLOTS],
	pub deck: List<MAX_PILE>,
	pub wild_loc_pile: i32,
	pub wild_ind_pile: i32,
	pub pending: Pending,
	// players who still owe money after income (a queue, front first)
	pub shortfall: [u8; MAX_P],
	pub shortfall_len: usize,
	pub era_ending: bool,
	pub era_scores: [EraScore; 2],
	pub num_era_scores: usize,
	pub over: bool,
	pub result: Option<GameResult>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Step {
	Build { card: u8, slot: u8, ind: u8 },
	Link { card: u8, link: u8 },
	Link2 { link: u8 },
	Develop { card: u8, ind: u8 },
	Develop2 { ind: u8 },
	Sell { card: u8, slot: u8, merchant: u8, mbeer: bool },
	Sell2 { slot: u8, merchant: u8, mbeer: bool },
	FreeDev { ind: u8 },
	Loan { card: u8 },
	Scout { cards: [u8; 3] },
	Pass { card: u8 },
	Stop,
	ShortSell { slot: u8 },
}

// ---------------------------------------------------------------------------
// Static helpers
// ---------------------------------------------------------------------------

#[inline]
pub fn tile_of(ty: usize, level: i32) -> &'static TileLevel {
	&TILES[ty][(level - 1) as usize]
}

#[inline]
pub fn tile_level(t: &Tile) -> &'static TileLevel {
	tile_of(t.ty as usize, t.level as i32)
}

#[inline]
pub fn is_sellable(ty: usize) -> bool {
	(SELLABLE_MASK >> ty) & 1 == 1
}

#[inline]
pub fn is_city_loc(loc: usize) -> bool {
	loc < NUM_CITIES
}

#[inline]
pub fn is_merchant_loc(loc: usize) -> bool {
	loc >= FIRST_MERCHANT
}

fn ceil_div(a: i32, b: i32) -> i32 {
	// a >= 0, b > 0
	(a + b - 1) / b
}

pub fn income_level(space: i32) -> i32 {
	if space <= 10 {
		return space - 10;
	}
	if space <= 30 {
		return ceil_div(space - 10, 2);
	}
	if space <= 60 {
		return 10 + ceil_div(space - 30, 3);
	}
	if space <= 96 {
		return 20 + ceil_div(space - 60, 4);
	}
	30
}

pub fn highest_space_of_level(level: i32) -> i32 {
	if level <= 0 {
		return level + 10;
	}
	if level <= 10 {
		return 10 + 2 * level;
	}
	if level <= 20 {
		return 30 + 3 * (level - 10);
	}
	if level <= 29 {
		return 60 + 4 * (level - 20);
	}
	99
}

pub fn deck_for(num_players: usize) -> List<MAX_PILE> {
	let mut d = List::<MAX_PILE>::new();
	for i in 0..WILD_LOC_CARD {
		if CARDS[i].min_players <= num_players {
			d.push(i as u8);
		}
	}
	d
}

pub fn coal_price(market_count: i32) -> i32 {
	if market_count > 0 {
		COAL_PRICES[COAL_PRICES.len() - market_count as usize]
	} else {
		COAL_EMPTY_PRICE
	}
}

pub fn iron_price(market_count: i32) -> i32 {
	if market_count > 0 {
		IRON_PRICES[IRON_PRICES.len() - market_count as usize]
	} else {
		IRON_EMPTY_PRICE
	}
}

// Connected components of the built-link graph (links of any player connect).
pub fn components(links: &[i8; NUM_LINKS]) -> [i8; NUM_LOCS] {
	let mut comp = [-1i8; NUM_LOCS];
	let mut stack = [0usize; NUM_LOCS];
	let mut c = 0i8;
	for start in 0..NUM_LOCS {
		if comp[start] != -1 {
			continue;
		}
		comp[start] = c;
		let mut sp = 0;
		stack[sp] = start;
		sp += 1;
		while sp > 0 {
			sp -= 1;
			let u = stack[sp];
			for &li in LOC_LINKS[u] {
				if links[li] < 0 {
					continue;
				}
				for &v in LINKS[li].ends {
					if comp[v] == -1 {
						comp[v] = c;
						stack[sp] = v;
						sp += 1;
					}
				}
			}
		}
		c += 1;
	}
	comp
}

// Link-count distance from the nearest of `starts` over built links; -1 = not connected.
pub fn distances(links: &[i8; NUM_LINKS], starts: &[usize]) -> [i8; NUM_LOCS] {
	let mut dist = [-1i8; NUM_LOCS];
	let mut queue = [0usize; NUM_LOCS];
	let mut qn = 0;
	for &st in starts {
		if dist[st] == -1 {
			dist[st] = 0;
			queue[qn] = st;
			qn += 1;
		}
	}
	let mut qi = 0;
	while qi < qn {
		let u = queue[qi];
		qi += 1;
		let du = dist[u];
		for &li in LOC_LINKS[u] {
			if links[li] < 0 {
				continue;
			}
			for &v in LINKS[li].ends {
				if dist[v] == -1 {
					dist[v] = du + 1;
					queue[qn] = v;
					qn += 1;
				}
			}
		}
	}
	dist
}

// Distances from single locations over the current links, computed once per location
// (legal_steps checks many builds at the same location).
pub struct DistCache {
	done: [bool; NUM_LOCS],
	dist: [[i8; NUM_LOCS]; NUM_LOCS],
}

impl DistCache {
	pub fn new() -> Self {
		DistCache { done: [false; NUM_LOCS], dist: [[-1; NUM_LOCS]; NUM_LOCS] }
	}
	fn from(&mut self, links: &[i8; NUM_LINKS], loc: usize) -> [i8; NUM_LOCS] {
		if !self.done[loc] {
			self.dist[loc] = distances(links, &[loc]);
			self.done[loc] = true;
		}
		self.dist[loc]
	}
}

fn merchant_reachable(dist: &[i8; NUM_LOCS]) -> bool {
	MERCHANT_SLOTS.iter().any(|m| dist[m.loc] >= 0)
}

fn card_allows_build(card: u8, loc: usize, ind: usize, net_ok: bool) -> bool {
	let c = &CARDS[card as usize];
	match c.kind {
		CARD_LOC => is_city_loc(loc) && c.loc == loc as i32,
		CARD_IND => (c.mask >> ind) & 1 == 1 && net_ok,
		// ruling 9: never a farm brewery
		CARD_WILD_LOC => is_city_loc(loc),
		CARD_WILD_IND => net_ok,
		_ => false,
	}
}

// Resource plans: the sources in consumption order (slot index or MARKET) plus market money.
#[derive(Clone, Copy)]
pub struct ResPlan {
	pub src: [i32; 2],
	pub n: usize,
	pub cost: i32,
}

impl ResPlan {
	const EMPTY: ResPlan = ResPlan { src: [0; 2], n: 0, cost: 0 };
	fn push(&mut self, x: i32) {
		self.src[self.n] = x;
		self.n += 1;
	}
	pub fn sources(&self) -> &[i32] {
		&self.src[..self.n]
	}
}

#[derive(Clone, Copy)]
struct BuildPlan {
	tile: &'static TileLevel,
	coal: ResPlan,
	iron: ResPlan,
	total: i32,
}

#[derive(Clone, Copy)]
struct LinkPlan {
	coal: ResPlan,
	beer: ResPlan,
	total: i32,
}

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------

pub fn new_game(num_players: usize, seed: u32) -> State {
	assert!((2..=4).contains(&num_players), "2-4 players");
	let mut rng = seed_rng(seed);
	let mut order = [0u8; MAX_P];
	for i in 0..num_players {
		order[i] = i as u8;
	}
	shuffle(&mut order[..num_players], &mut rng);
	let mix_src = MERCHANT_TILE_MIX[num_players];
	let mut mix = [0i32; 16];
	mix[..mix_src.len()].copy_from_slice(mix_src);
	let mut mix_len = mix_src.len();
	shuffle(&mut mix[..mix_len], &mut rng);
	let mut merch_tiles = [0i32; NUM_MERCHANT_SLOTS];
	let mut merch_beer = [false; NUM_MERCHANT_SLOTS];
	for (i, m) in MERCHANT_SLOTS.iter().enumerate() {
		if m.min_players > num_players {
			merch_tiles[i] = -1;
			merch_beer[i] = false;
		} else {
			mix_len -= 1;
			let tile = mix[mix_len];
			merch_tiles[i] = tile;
			merch_beer[i] = tile > 0;
		}
	}
	let p0 = Player {
		money: START_MONEY,
		income_space: START_INCOME_SPACE,
		vp: 0,
		hand: List::new(),
		discard: List::new(),
		mat: [0; NUM_INDUSTRIES],
		spent: 0,
	};
	let mut deck = deck_for(num_players);
	let n = deck.len();
	shuffle(&mut deck.v[..n], &mut rng);
	let mut s = State {
		num_players,
		rng,
		era: CANAL,
		round: 1,
		first_round: true,
		order,
		turn_pos: 0,
		actions_done: 0,
		players: [p0; MAX_P],
		slots: [None; NUM_SLOTS],
		links: [-1; NUM_LINKS],
		coal_market: COAL_MARKET_START,
		iron_market: IRON_MARKET_START,
		merch_tiles,
		merch_beer,
		deck,
		wild_loc_pile: WILD_PILE_SIZE,
		wild_ind_pile: WILD_PILE_SIZE,
		pending: Pending::None,
		shortfall: [0; MAX_P],
		shortfall_len: 0,
		era_ending: false,
		era_scores: [EraScore::default(); 2],
		num_era_scores: 0,
		over: false,
		result: None,
	};
	// ruling 12: deal 8, then one face-down card into each discard pile
	for p in 0..num_players {
		s.draw_up_to(p);
	}
	for p in 0..num_players {
		if let Some(c) = s.deck.pop() {
			s.players[p].discard.push(c);
		}
	}
	s
}

impl State {
	// -----------------------------------------------------------------------
	// Queries
	// -----------------------------------------------------------------------

	#[inline]
	pub fn to_move(&self) -> usize {
		if self.shortfall_len > 0 {
			return self.shortfall[0] as usize;
		}
		self.order[self.turn_pos] as usize
	}

	pub fn actions_per_turn(&self) -> i32 {
		if self.first_round {
			1
		} else {
			2
		}
	}

	pub fn player_income_level(&self, p: usize) -> i32 {
		income_level(self.players[p].income_space)
	}

	pub fn next_tile(&self, p: usize, ty: usize) -> Option<&'static TileLevel> {
		let i = self.players[p].mat[ty] as usize;
		MAT[ty].get(i).map(|&lv| tile_of(ty, lv))
	}

	pub fn links_left(&self, p: usize) -> i32 {
		LINK_TILES - self.links.iter().filter(|&&o| o == p as i8).count() as i32
	}

	pub fn in_network(&self, p: usize, loc: usize) -> bool {
		for &si in LOC_SLOTS[loc] {
			if let Some(t) = &self.slots[si] {
				if t.owner as usize == p {
					return true;
				}
			}
		}
		for &li in LOC_LINKS[loc] {
			if self.links[li] == p as i8 {
				return true;
			}
		}
		false
	}

	pub fn has_presence(&self, p: usize) -> bool {
		self.has_industry(p) || self.links.contains(&(p as i8))
	}

	fn has_industry(&self, p: usize) -> bool {
		self.slots.iter().any(|t| matches!(t, Some(t) if t.owner as usize == p))
	}

	pub fn resource_depleted(&self, ty: usize) -> bool {
		if (if ty == COAL { self.coal_market } else { self.iron_market }) > 0 {
			return false;
		}
		!self.slots.iter().any(|t| matches!(t, Some(t) if t.ty as usize == ty && t.cubes > 0))
	}

	// Pick the canonical source among equally valid tiles: own tile first, then lowest slot.
	fn canonical(&self, p: usize, candidates: &[usize]) -> usize {
		let mut best = candidates[0];
		for &si in &candidates[1..] {
			let own_best = self.slots[best].unwrap().owner as usize == p;
			let own_si = self.slots[si].unwrap().owner as usize == p;
			if own_si && !own_best {
				best = si;
			}
		}
		if candidates.len() > 1 && SRC_ON.with(|x| x.get()) {
			return src_pick(candidates, best);
		}
		best
	}

	#[inline]
	fn remaining(&self, si: usize, taken: &[u8; NUM_SLOTS]) -> i32 {
		self.slots[si].unwrap().cubes as i32 - taken[si] as i32
	}

	// Ruling 3: nearest connected unflipped mine (any owner), ties to the canonical choice,
	// then the next nearest; only if no mine is connected, the market via a connected merchant.
	fn plan_coal(&self, p: usize, links: &[i8; NUM_LINKS], starts: &[usize], n: i32, taken: &mut [u8; NUM_SLOTS], cache: Option<&mut DistCache>) -> Option<ResPlan> {
		if n == 0 {
			return Some(ResPlan::EMPTY);
		}
		let dist = match cache {
			Some(c) if starts.len() == 1 => c.from(links, starts[0]),
			_ => distances(links, starts),
		};
		self.plan_coal_dist(p, &dist, n, taken)
	}

	fn plan_coal_dist(&self, p: usize, dist: &[i8; NUM_LOCS], n: i32, taken: &mut [u8; NUM_SLOTS]) -> Option<ResPlan> {
		let mut plan = ResPlan::EMPTY;
		if n == 0 {
			return Some(plan);
		}
		let mut market = self.coal_market;
		for _ in 0..n {
			let mut best = 127i8;
			for si in 0..NUM_SLOTS {
				if let Some(t) = &self.slots[si] {
					if t.ty as usize == COAL && self.remaining(si, taken) > 0 {
						let d = dist[SLOTS[si].loc];
						if d >= 0 && d < best {
							best = d;
						}
					}
				}
			}
			if best < 127 {
				let mut tied = [0usize; NUM_SLOTS];
				let mut nt = 0;
				for si in 0..NUM_SLOTS {
					if let Some(t) = &self.slots[si] {
						if t.ty as usize == COAL && self.remaining(si, taken) > 0 && dist[SLOTS[si].loc] == best {
							tied[nt] = si;
							nt += 1;
						}
					}
				}
				let pick = self.canonical(p, &tied[..nt]);
				taken[pick] += 1;
				plan.push(pick as i32);
			} else {
				if !merchant_reachable(&dist) {
					return None;
				}
				plan.cost += coal_price(market);
				if market > 0 {
					market -= 1;
				}
				plan.push(MARKET);
			}
		}
		Some(plan)
	}

	// Iron: any unflipped iron works, no connection needed; market only when none has cubes.
	fn plan_iron(&self, p: usize, n: i32, taken: &mut [u8; NUM_SLOTS]) -> ResPlan {
		let mut plan = ResPlan::EMPTY;
		let mut market = self.iron_market;
		for _ in 0..n {
			let mut works = [0usize; NUM_SLOTS];
			let mut nw = 0;
			for si in 0..NUM_SLOTS {
				if let Some(t) = &self.slots[si] {
					if t.ty as usize == IRON && self.remaining(si, taken) > 0 {
						works[nw] = si;
						nw += 1;
					}
				}
			}
			if nw > 0 {
				let pick = self.canonical(p, &works[..nw]);
				taken[pick] += 1;
				plan.push(pick as i32);
			} else {
				plan.cost += iron_price(market);
				if market > 0 {
					market -= 1;
				}
				plan.push(MARKET);
			}
		}
		plan
	}

	// Beer from breweries: own anywhere; an opponent's only if connected to `loc` (comp).
	fn plan_beer(&self, p: usize, loc: usize, comp: &[i8; NUM_LOCS], n: i32, taken: &mut [u8; NUM_SLOTS]) -> Option<ResPlan> {
		let mut out = ResPlan::EMPTY;
		for _ in 0..n {
			let mut usable = [0usize; NUM_SLOTS];
			let mut nu = 0;
			for si in 0..NUM_SLOTS {
				if let Some(t) = &self.slots[si] {
					if t.ty as usize != BREWERY || self.remaining(si, taken) <= 0 {
						continue;
					}
					if t.owner as usize == p || comp[SLOTS[si].loc] == comp[loc] {
						usable[nu] = si;
						nu += 1;
					}
				}
			}
			if nu == 0 {
				return None;
			}
			let pick = self.canonical(p, &usable[..nu]);
			taken[pick] += 1;
			out.push(pick as i32);
		}
		Some(out)
	}

	// -----------------------------------------------------------------------
	// Per-action checks
	// -----------------------------------------------------------------------

	fn build_core(&self, p: usize, slot: usize, ind: usize, cache: Option<&mut DistCache>) -> Option<BuildPlan> {
		let sd = &SLOTS[slot];
		if (sd.mask >> ind) & 1 == 0 {
			return None;
		}
		let tile = self.next_tile(p, ind)?;
		if if self.era == CANAL { !tile.canal } else { !tile.rail } {
			return None;
		}
		if self.era == CANAL {
			for &other in LOC_SLOTS[sd.loc] {
				if other != slot {
					if let Some(t) = &self.slots[other] {
						if t.owner as usize == p {
							return None;
						}
					}
				}
			}
		}
		if let Some(existing) = &self.slots[slot] {
			if existing.ty as usize != ind || tile.level <= existing.level as i32 {
				return None;
			}
			if existing.owner as usize != p {
				if ind != COAL && ind != IRON {
					return None;
				}
				if !self.resource_depleted(ind) {
					return None;
				}
			}
		} else if sd.types.len() > 1 {
			for &other in LOC_SLOTS[sd.loc] {
				let od = &SLOTS[other];
				if other != slot && self.slots[other].is_none() && od.types.len() == 1 && od.types[0] == ind {
					return None;
				}
			}
		}
		let mut taken = [0u8; NUM_SLOTS];
		let coal = self.plan_coal(p, &self.links, &[sd.loc], tile.coal, &mut taken, cache)?;
		let iron = self.plan_iron(p, tile.iron, &mut taken);
		let total = tile.cost + coal.cost + iron.cost;
		if total > self.players[p].money {
			return None;
		}
		Some(BuildPlan { tile, coal, iron, total })
	}

	fn link_adjacent(&self, p: usize, link: usize) -> bool {
		LINKS[link].ends.iter().any(|&e| self.in_network(p, e))
	}

	fn link_core(&self, p: usize, link: usize) -> Option<LinkPlan> {
		let ld = &LINKS[link];
		if self.links[link] >= 0 {
			return None;
		}
		if if self.era == CANAL { !ld.canal } else { !ld.rail } {
			return None;
		}
		if self.links_left(p) < 1 {
			return None;
		}
		if !self.link_adjacent(p, link) && self.has_presence(p) {
			return None;
		}
		let money = self.players[p].money;
		if self.era == CANAL {
			return if CANAL_COST <= money { Some(LinkPlan { coal: ResPlan::EMPTY, beer: ResPlan::EMPTY, total: CANAL_COST }) } else { None };
		}
		// ruling 3: the link counts as connected for its own coal
		let mut links = self.links;
		links[link] = p as i8;
		let mut taken = [0u8; NUM_SLOTS];
		let coal = self.plan_coal(p, &links, ld.ends, 1, &mut taken, None)?;
		let total = RAIL_COST + coal.cost;
		if total <= money {
			Some(LinkPlan { coal, beer: ResPlan::EMPTY, total })
		} else {
			None
		}
	}

	fn link2_core(&self, p: usize, link: usize) -> Option<LinkPlan> {
		let ld = &LINKS[link];
		if self.links[link] >= 0 || !ld.rail || self.links_left(p) < 1 {
			return None;
		}
		if !self.link_adjacent(p, link) {
			return None;
		}
		let mut links = self.links;
		links[link] = p as i8;
		let mut taken = [0u8; NUM_SLOTS];
		let coal = self.plan_coal(p, &links, ld.ends, 1, &mut taken, None)?;
		// ruling 4: brewery beer only; an opponent's must connect to this second link
		let comp = components(&links);
		let beer = self.plan_beer(p, ld.ends[0], &comp, 1, &mut taken)?;
		let total = DOUBLE_RAIL_COST - RAIL_COST + coal.cost;
		if total <= self.players[p].money {
			Some(LinkPlan { coal, beer, total })
		} else {
			None
		}
	}

	fn develop_core(&self, p: usize, ind: usize) -> Option<ResPlan> {
		let tile = self.next_tile(p, ind)?;
		if !tile.dev {
			return None;
		}
		let mut taken = [0u8; NUM_SLOTS];
		let iron = self.plan_iron(p, 1, &mut taken);
		if iron.cost > self.players[p].money {
			return None;
		}
		Some(iron)
	}

	pub(crate) fn sell_core(&self, p: usize, slot: usize, merchant: usize, mbeer: bool, comp: &[i8; NUM_LOCS]) -> Option<ResPlan> {
		let t = self.slots[slot]?;
		if t.owner as usize != p || t.flipped || !is_sellable(t.ty as usize) {
			return None;
		}
		let mt = self.merch_tiles[merchant];
		if mt <= 0 || (mt >> t.ty) & 1 == 0 {
			return None;
		}
		let loc = SLOTS[slot].loc;
		if comp[MERCHANT_SLOTS[merchant].loc] != comp[loc] {
			return None;
		}
		let need = tile_level(&t).beer;
		if mbeer && (need == 0 || !self.merch_beer[merchant]) {
			return None;
		}
		let mut taken = [0u8; NUM_SLOTS];
		self.plan_beer(p, loc, comp, need - if mbeer { 1 } else { 0 }, &mut taken)
	}

	fn can_scout(&self, p: usize) -> bool {
		let hand = &self.players[p].hand;
		hand.len() >= 3
			&& !hand.contains(WILD_LOC_CARD as u8)
			&& !hand.contains(WILD_IND_CARD as u8)
			&& self.wild_loc_pile > 0
			&& self.wild_ind_pile > 0
	}

	fn can_loan(&self, p: usize) -> bool {
		self.player_income_level(p) - LOAN_LEVELS >= MIN_INCOME_LEVEL
	}

	// developable types in increasing order
	fn developable_types(&self, p: usize) -> ([u8; NUM_INDUSTRIES], usize) {
		let mut out = [0u8; NUM_INDUSTRIES];
		let mut n = 0;
		for ind in 0..NUM_INDUSTRIES {
			if let Some(t) = self.next_tile(p, ind) {
				if t.dev {
					out[n] = ind as u8;
					n += 1;
				}
			}
		}
		(out, n)
	}

	// merchantChoiceKey: without merchant beer any space at the location; with merchant beer
	// only spaces with the same tile
	fn merchant_choice_key(&self, merchant: usize, mbeer: bool) -> i64 {
		let loc = MERCHANT_SLOTS[merchant].loc as i64;
		if mbeer {
			1_000_000 + loc * 1000 + self.merch_tiles[merchant] as i64
		} else {
			loc
		}
	}

	fn sell_targets(&self, p: usize, comp: &[i8; NUM_LOCS], out: &mut Vec<(u8, u8, bool)>) {
		for slot in 0..NUM_SLOTS {
			let t = match self.slots[slot] {
				Some(t) => t,
				None => continue,
			};
			if t.owner as usize != p || t.flipped || !is_sellable(t.ty as usize) {
				continue;
			}
			let mut seen = [0i64; 2 * NUM_MERCHANT_SLOTS];
			let mut ns = 0;
			for m in 0..NUM_MERCHANT_SLOTS {
				for mbeer in [true, false] {
					let key = self.merchant_choice_key(m, mbeer);
					if seen[..ns].contains(&key) {
						continue;
					}
					if self.sell_core(p, slot, m, mbeer, comp).is_some() {
						seen[ns] = key;
						ns += 1;
						out.push((slot as u8, m as u8, mbeer));
					}
				}
			}
		}
	}

	// -----------------------------------------------------------------------
	// Legal steps (resource sources left to the canonical choice)
	// -----------------------------------------------------------------------

	pub fn legal_steps(&self) -> Vec<Step> {
		let mut out = Vec::with_capacity(96);
		self.legal_steps_into(&mut out);
		out
	}

	pub fn legal_steps_into(&self, out: &mut Vec<Step>) {
		out.clear();
		if self.over {
			return;
		}
		let p = self.to_move();
		if self.shortfall_len > 0 {
			for slot in 0..NUM_SLOTS {
				if let Some(t) = &self.slots[slot] {
					if t.owner as usize == p {
						out.push(Step::ShortSell { slot: slot as u8 });
					}
				}
			}
			return;
		}
		match self.pending {
			Pending::None => {}
			Pending::Rail2 => {
				let mut f = Fast::new(self, p);
				let comp = components(&self.links);
				for link in 0..NUM_LINKS {
					if self.link2_fast(&mut f, &comp, link) {
						out.push(Step::Link2 { link: link as u8 });
					}
				}
				out.push(Step::Stop);
				return;
			}
			Pending::Dev2 => {
				let f = Fast::new(self, p);
				let (types, n) = self.developable_types(p);
				for &ind in &types[..n] {
					if self.develop_fast(&f, ind as usize) {
						out.push(Step::Develop2 { ind });
					}
				}
				out.push(Step::Stop);
				return;
			}
			Pending::Sell { .. } => {
				let mut targets = Vec::new();
				self.sell_targets(p, &components(&self.links), &mut targets);
				for (slot, merchant, mbeer) in targets {
					out.push(Step::Sell2 { slot, merchant, mbeer });
				}
				out.push(Step::Stop);
				return;
			}
			Pending::FreeDev { .. } => {
				// ruling 16: no "stop" here; entered only while a removable tile exists
				let (types, n) = self.developable_types(p);
				for &ind in &types[..n] {
					out.push(Step::FreeDev { ind });
				}
				return;
			}
		}

		let player = &self.players[p];
		// one representative card per group of interchangeable cards
		let mut cards = [0u8; MAX_HAND];
		let mut nc = 0;
		{
			let mut seen = [i32::MIN; MAX_HAND];
			for &c in player.hand.as_slice() {
				let sig = CARDS[c as usize].sig;
				if !seen[..nc].contains(&sig) {
					seen[nc] = sig;
					cards[nc] = c;
					nc += 1;
				}
			}
		}
		let cards = &cards[..nc];
		let mut f = Fast::new(self, p);
		let mut net = [false; NUM_LOCS];
		for loc in 0..NUM_LOCS {
			net[loc] = f.in_net[loc] || !f.presence;
		}

		for slot in 0..NUM_SLOTS {
			let sd = &SLOTS[slot];
			for &ind in sd.types {
				let any_card = cards.iter().any(|&c| card_allows_build(c, sd.loc, ind, net[sd.loc]));
				if !any_card || !self.build_fast(&mut f, slot, ind) {
					continue;
				}
				for &c in cards {
					if card_allows_build(c, sd.loc, ind, net[sd.loc]) {
						out.push(Step::Build { card: c, slot: slot as u8, ind: ind as u8 });
					}
				}
			}
		}

		for link in 0..NUM_LINKS {
			if self.link_fast(&mut f, link) {
				for &c in cards {
					out.push(Step::Link { card: c, link: link as u8 });
				}
			}
		}

		let (types, n) = self.developable_types(p);
		for &ind in &types[..n] {
			if self.develop_fast(&f, ind as usize) {
				for &c in cards {
					out.push(Step::Develop { card: c, ind });
				}
			}
		}

		let mut targets = Vec::new();
		self.sell_targets(p, &components(&self.links), &mut targets);
		for (slot, merchant, mbeer) in targets {
			for &c in cards {
				out.push(Step::Sell { card: c, slot, merchant, mbeer });
			}
		}

		if self.can_loan(p) {
			for &c in cards {
				out.push(Step::Loan { card: c });
			}
		}

		if self.can_scout(p) {
			let hand = player.hand.as_slice();
			// sig < 256 for every card: the sorted trio packs into one u32
			let mut seen = [0u32; 220];
			let mut ns = 0;
			for i in 0..hand.len() {
				for j in i + 1..hand.len() {
					for k in j + 1..hand.len() {
						let trio = [hand[i], hand[j], hand[k]];
						let mut key = [CARDS[trio[0] as usize].sig, CARDS[trio[1] as usize].sig, CARDS[trio[2] as usize].sig];
						key.sort_unstable();
						let packed = ((key[0] as u32) << 16) | ((key[1] as u32) << 8) | key[2] as u32;
						if !seen[..ns].contains(&packed) {
							seen[ns] = packed;
							ns += 1;
							out.push(Step::Scout { cards: trio });
						}
					}
				}
			}
		}

		for &c in cards {
			out.push(Step::Pass { card: c });
		}
	}

	// -----------------------------------------------------------------------
	// Applying steps (panics on an illegal step: self-play only applies legal ones)
	// -----------------------------------------------------------------------

	fn discard_card(&mut self, p: usize, card: u8) {
		let player = &mut self.players[p];
		let i = player.hand.as_slice().iter().position(|&c| c == card).expect("card not in hand");
		player.hand.remove_at(i);
		if card as usize == WILD_LOC_CARD {
			self.wild_loc_pile += 1;
		} else if card as usize == WILD_IND_CARD {
			self.wild_ind_pile += 1;
		} else {
			player.discard.push(card);
		}
	}

	fn spend(&mut self, p: usize, amount: i32) {
		let player = &mut self.players[p];
		player.money -= amount;
		player.spent += amount;
	}

	fn flip(&mut self, si: usize) {
		let t = self.slots[si].as_mut().unwrap();
		if t.flipped {
			return;
		}
		t.flipped = true;
		let income = tile_level(t).income;
		let player = &mut self.players[t.owner as usize];
		player.income_space = MAX_INCOME_SPACE.min(player.income_space + income);
	}

	fn take_cube(&mut self, si: usize) {
		let t = self.slots[si].as_mut().unwrap();
		t.cubes -= 1;
		if t.cubes == 0 {
			self.flip(si);
		}
	}

	fn consume_coal(&mut self, src: &[i32]) {
		for &si in src {
			if si == MARKET {
				if self.coal_market > 0 {
					self.coal_market -= 1;
				}
			} else {
				self.take_cube(si as usize);
			}
		}
	}

	fn consume_iron(&mut self, src: &[i32]) {
		for &si in src {
			if si == MARKET {
				if self.iron_market > 0 {
					self.iron_market -= 1;
				}
			} else {
				self.take_cube(si as usize);
			}
		}
	}

	// A new mine/works moves cubes to the most expensive empty market spaces; the owner is
	// paid for each. An emptied tile flips at once.
	fn sell_to_market(&mut self, p: usize, si: usize) {
		let ty = self.slots[si].unwrap().ty as usize;
		let prices: &[i32] = if ty == COAL { &COAL_PRICES } else { &IRON_PRICES };
		let mut gained = 0;
		loop {
			let t = self.slots[si].unwrap();
			if t.cubes <= 0 {
				break;
			}
			let count = if ty == COAL { self.coal_market } else { self.iron_market };
			if count as usize >= prices.len() {
				break;
			}
			gained += prices[prices.len() - count as usize - 1];
			if ty == COAL {
				self.coal_market += 1;
			} else {
				self.iron_market += 1;
			}
			self.slots[si].as_mut().unwrap().cubes -= 1;
		}
		self.players[p].money += gained;
		if self.slots[si].unwrap().cubes == 0 {
			self.flip(si);
		}
	}

	fn apply_sell(&mut self, p: usize, slot: usize, merchant: usize, mbeer: bool, beer: &ResPlan) {
		if mbeer {
			self.merch_beer[merchant] = false;
			let m = &MERCHANT_SLOTS[merchant];
			let player = &mut self.players[p];
			match m.bonus {
				BONUS_VP => player.vp += m.amount,
				BONUS_MONEY => player.money += m.amount,
				BONUS_INCOME => player.income_space = MAX_INCOME_SPACE.min(player.income_space + m.amount),
				_ => {}
			}
		}
		for &si in beer.sources() {
			self.take_cube(si as usize);
		}
		self.flip(slot);
		let gloucester = mbeer && MERCHANT_SLOTS[merchant].bonus == BONUS_DEVELOP;
		let earned = if let Pending::Sell { free_dev } = self.pending { free_dev } else { 0 };
		self.pending = Pending::Sell { free_dev: earned + if gloucester { 1 } else { 0 } };
	}

	pub fn apply_step(&mut self, step: Step) {
		assert!(!self.over, "game over");
		let p = self.to_move();

		if self.shortfall_len > 0 {
			let slot = match step {
				Step::ShortSell { slot } => slot as usize,
				_ => panic!("illegal step {:?}", step),
			};
			let t = self.slots[slot].expect("illegal shortSell");
			assert!(t.owner as usize == p);
			// ruling 6: half the printed cost, rounded down; stop as soon as covered
			self.players[p].money += tile_level(&t).cost.div_euclid(2);
			self.slots[slot] = None;
			if self.players[p].money >= 0 || !self.has_industry(p) {
				let player = &mut self.players[p];
				if player.money < 0 {
					player.vp = 0.max(player.vp + player.money);
					player.money = 0;
				}
				self.shortfall.copy_within(1..MAX_P, 0);
				self.shortfall_len -= 1;
				if self.shortfall_len == 0 {
					self.finish_round();
				}
			}
			return;
		}

		if self.pending != Pending::None {
			self.apply_continuation(p, step);
			self.auto_stop();
			return;
		}

		match step {
			Step::Build { card, slot, ind } => {
				let (slot, ind) = (slot as usize, ind as usize);
				let sd = &SLOTS[slot];
				let net_ok = self.in_network(p, sd.loc) || !self.has_presence(p);
				assert!(self.players[p].hand.contains(card) && card_allows_build(card, sd.loc, ind, net_ok), "illegal {:?}", step);
				let plan = src_scope(|| self.build_core(p, slot, ind, None)).unwrap_or_else(|| panic!("illegal {:?}", step));
				self.discard_card(p, card);
				self.spend(p, plan.total);
				self.consume_coal(plan.coal.sources());
				self.consume_iron(plan.iron.sources());
				self.players[p].mat[ind] += 1;
				let cubes = if ind == BREWERY { if self.era == RAIL { 2 } else { 1 } } else { plan.tile.cubes };
				self.slots[slot] = Some(Tile { owner: p as u8, ty: ind as u8, level: plan.tile.level as u8, flipped: false, cubes: cubes as i8 });
				if ind == IRON {
					self.sell_to_market(p, slot);
				} else if ind == COAL && merchant_reachable(&distances(&self.links, &[sd.loc])) {
					self.sell_to_market(p, slot);
				}
				self.finish_action();
			}
			Step::Link { card, link } => {
				let link = link as usize;
				assert!(self.players[p].hand.contains(card), "illegal {:?}", step);
				let plan = src_scope(|| self.link_core(p, link)).unwrap_or_else(|| panic!("illegal {:?}", step));
				self.discard_card(p, card);
				self.links[link] = p as i8;
				self.spend(p, plan.total);
				self.consume_coal(plan.coal.sources());
				if self.era == RAIL {
					self.pending = Pending::Rail2;
					self.auto_stop();
				} else {
					self.finish_action();
				}
			}
			Step::Develop { card, ind } => {
				let ind = ind as usize;
				assert!(self.players[p].hand.contains(card), "illegal {:?}", step);
				let iron = src_scope(|| self.develop_core(p, ind)).unwrap_or_else(|| panic!("illegal {:?}", step));
				self.discard_card(p, card);
				self.spend(p, iron.cost);
				self.consume_iron(iron.sources());
				self.players[p].mat[ind] += 1;
				self.pending = Pending::Dev2;
				self.auto_stop();
			}
			Step::Sell { card, slot, merchant, mbeer } => {
				assert!(self.players[p].hand.contains(card), "illegal {:?}", step);
				let comp = components(&self.links);
				let plan = src_scope(|| self.sell_core(p, slot as usize, merchant as usize, mbeer, &comp)).unwrap_or_else(|| panic!("illegal {:?}", step));
				self.discard_card(p, card);
				self.apply_sell(p, slot as usize, merchant as usize, mbeer, &plan);
				self.auto_stop();
			}
			Step::Loan { card } => {
				assert!(self.players[p].hand.contains(card) && self.can_loan(p), "illegal {:?}", step);
				self.discard_card(p, card);
				self.players[p].money += LOAN_AMOUNT;
				self.players[p].income_space = highest_space_of_level(self.player_income_level(p) - LOAN_LEVELS);
				self.finish_action();
			}
			Step::Scout { cards } => {
				assert!(
					self.can_scout(p)
						&& cards[0] != cards[1]
						&& cards[0] != cards[2]
						&& cards[1] != cards[2]
						&& cards.iter().all(|&c| self.players[p].hand.contains(c)),
					"illegal {:?}",
					step
				);
				for c in cards {
					self.discard_card(p, c);
				}
				self.players[p].hand.push(WILD_LOC_CARD as u8);
				self.players[p].hand.push(WILD_IND_CARD as u8);
				self.wild_loc_pile -= 1;
				self.wild_ind_pile -= 1;
				self.finish_action();
			}
			Step::Pass { card } => {
				assert!(self.players[p].hand.contains(card), "illegal {:?}", step);
				self.discard_card(p, card);
				self.finish_action();
			}
			_ => panic!("illegal step {:?}", step),
		}
	}

	// apply_step with explicit resource sources: `picks` are slots for the resource decisions
	// that have more than one candidate tile, in order (missing ones: canonical). Returns the
	// candidate lists met, or None (state unchanged) when a pick was not a candidate.
	pub fn apply_step_sources(&mut self, step: Step, picks: &[u8]) -> Option<Vec<Vec<u8>>> {
		let before = *self;
		SRC.with(|c| *c.borrow_mut() = Some(SrcCursor { picks: picks.to_vec(), k: 0, cands: Vec::new(), bad: false }));
		self.apply_step(step);
		let cur = SRC.with(|c| c.borrow_mut().take()).unwrap();
		if cur.bad {
			*self = before;
			return None;
		}
		Some(cur.cands)
	}

	// Every distinct outcome of `step` over its legal resource sources (public effect: tiles,
	// money, VP, income, markets); out[0] is the canonical one.
	pub fn source_outcomes(&self, step: Step, out: &mut Vec<State>) {
		out.clear();
		let mut s = *self;
		let cands = s.apply_step_sources(step, &[]).expect("canonical sources");
		out.push(s);
		if cands.is_empty() {
			return;
		}
		let mut prefix = Vec::new();
		self.source_rec(step, &mut prefix, out);
	}

	fn source_rec(&self, step: Step, prefix: &mut Vec<u8>, out: &mut Vec<State>) {
		let mut s = *self;
		let cands = s.apply_step_sources(step, prefix).expect("candidate pick");
		if cands.len() <= prefix.len() {
			if !out.iter().any(|o| o.same_outcome(&s)) {
				out.push(s);
			}
			return;
		}
		for c in cands[prefix.len()].clone() {
			prefix.push(c);
			self.source_rec(step, prefix, out);
			prefix.pop();
		}
	}

	fn same_outcome(&self, o: &State) -> bool {
		self.slots == o.slots
			&& self.coal_market == o.coal_market
			&& self.iron_market == o.iron_market
			&& (0..self.num_players).all(|q| {
				let (a, b) = (&self.players[q], &o.players[q]);
				a.money == b.money && a.vp == b.vp && a.income_space == b.income_space
			})
	}

	fn apply_continuation(&mut self, p: usize, step: Step) {
		let pending = self.pending;
		if step == Step::Stop {
			// ruling 16: the Gloucester develop is mandatory once its beer is drunk
			if let Pending::FreeDev { .. } = pending {
				panic!("illegal stop");
			}
			if let Pending::Sell { free_dev } = pending {
				if free_dev > 0 && self.developable_types(p).1 > 0 {
					self.pending = Pending::FreeDev { n: free_dev };
					return;
				}
			}
			self.pending = Pending::None;
			self.finish_action();
			return;
		}
		match (pending, step) {
			(Pending::Rail2, Step::Link2 { link }) => {
				let link = link as usize;
				let plan = src_scope(|| self.link2_core(p, link)).unwrap_or_else(|| panic!("illegal {:?}", step));
				self.links[link] = p as i8;
				self.spend(p, plan.total);
				self.consume_coal(plan.coal.sources());
				for &si in plan.beer.sources() {
					self.take_cube(si as usize);
				}
				self.pending = Pending::None;
				self.finish_action();
			}
			(Pending::Dev2, Step::Develop2 { ind }) => {
				let ind = ind as usize;
				let iron = src_scope(|| self.develop_core(p, ind)).unwrap_or_else(|| panic!("illegal {:?}", step));
				self.spend(p, iron.cost);
				self.consume_iron(iron.sources());
				self.players[p].mat[ind] += 1;
				self.pending = Pending::None;
				self.finish_action();
			}
			(Pending::Sell { .. }, Step::Sell2 { slot, merchant, mbeer }) => {
				let comp = components(&self.links);
				let plan = src_scope(|| self.sell_core(p, slot as usize, merchant as usize, mbeer, &comp)).unwrap_or_else(|| panic!("illegal {:?}", step));
				self.apply_sell(p, slot as usize, merchant as usize, mbeer, &plan);
			}
			(Pending::FreeDev { n }, Step::FreeDev { ind }) => {
				// ruling 10: Gloucester removes the lowest tile of any type, no iron, not a lightbulb
				let ind = ind as usize;
				assert!(self.next_tile(p, ind).map(|t| t.dev).unwrap_or(false), "illegal {:?}", step);
				self.players[p].mat[ind] += 1;
				if n > 1 && self.developable_types(p).1 > 0 {
					self.pending = Pending::FreeDev { n: n - 1 };
				} else {
					self.pending = Pending::None;
					self.finish_action();
				}
			}
			_ => panic!("illegal step {:?} for {:?}", step, pending),
		}
	}

	// A continuation whose only option is "stop" resolves by itself.
	fn auto_stop(&mut self) {
		while self.pending != Pending::None && !self.over {
			let steps = self.legal_steps();
			if steps.len() != 1 || steps[0] != Step::Stop {
				return;
			}
			let p = self.to_move();
			self.apply_continuation(p, Step::Stop);
		}
	}

	fn draw_up_to(&mut self, p: usize) {
		while self.players[p].hand.len() < HAND_SIZE {
			match self.deck.pop() {
				Some(c) => self.players[p].hand.push(c),
				None => break,
			}
		}
	}

	fn finish_action(&mut self) {
		self.actions_done += 1;
		let p = self.order[self.turn_pos] as usize;
		if self.actions_done < self.actions_per_turn() && self.players[p].hand.len() > 0 {
			return;
		}
		self.draw_up_to(p);
		self.actions_done = 0;
		self.turn_pos += 1;
		self.advance_to_player_with_cards();
	}

	fn advance_to_player_with_cards(&mut self) {
		while self.turn_pos < self.num_players && self.players[self.order[self.turn_pos] as usize].hand.len() == 0 {
			self.turn_pos += 1;
		}
		if self.turn_pos >= self.num_players {
			self.end_round();
		}
	}

	fn end_round(&mut self) {
		let n = self.num_players;
		let era_ending = self.deck.len() == 0 && self.players[..n].iter().all(|pl| pl.hand.len() == 0);
		let final_round = era_ending && self.era == RAIL;
		// stable sort: ties keep their relative order
		let players = self.players;
		self.order[..n].sort_by_key(|&q| players[q as usize].spent);
		for pl in self.players[..n].iter_mut() {
			pl.spent = 0;
		}
		self.era_ending = era_ending;
		if !final_round {
			for i in 0..n {
				let p = self.order[i] as usize;
				let lvl = income_level(self.players[p].income_space);
				self.players[p].money += lvl;
				if self.players[p].money < 0 {
					if self.has_industry(p) {
						self.shortfall[self.shortfall_len] = p as u8;
						self.shortfall_len += 1;
					} else {
						let pl = &mut self.players[p];
						pl.vp = 0.max(pl.vp + pl.money);
						pl.money = 0;
					}
				}
			}
		}
		if self.shortfall_len == 0 {
			self.finish_round();
		}
	}

	fn finish_round(&mut self) {
		self.first_round = false;
		self.round += 1;
		self.turn_pos = 0;
		self.actions_done = 0;
		if !self.era_ending {
			self.advance_to_player_with_cards();
			return;
		}
		self.era_ending = false;
		self.score_era();
		if self.era == RAIL {
			self.end_game();
			return;
		}
		// ruling 1: canals and every level-1 tile on the board leave; level 2+ stay
		self.links = [-1; NUM_LINKS];
		for si in 0..NUM_SLOTS {
			if let Some(t) = &self.slots[si] {
				if t.level == 1 {
					self.slots[si] = None;
				}
			}
		}
		for m in 0..NUM_MERCHANT_SLOTS {
			self.merch_beer[m] = self.merch_tiles[m] > 0;
		}
		// ruling 12: every card (including the face-down discards) is reshuffled; no seeding
		self.deck = deck_for(self.num_players);
		let dn = self.deck.len();
		shuffle(&mut self.deck.v[..dn], &mut self.rng);
		for pl in self.players[..self.num_players].iter_mut() {
			pl.hand.clear();
			pl.discard.clear();
		}
		self.wild_loc_pile = WILD_PILE_SIZE;
		self.wild_ind_pile = WILD_PILE_SIZE;
		for p in 0..self.num_players {
			self.draw_up_to(p);
		}
		self.era = RAIL;
		self.round = 1;
	}

	// Ruling 11: each link scores the link icons of flipped tiles at the locations it touches,
	// plus 2 per merchant location; then every flipped tile scores its VP.
	pub fn era_score(&self) -> EraScore {
		let mut link = [0i32; MAX_P];
		let mut industry = [0i32; MAX_P];
		let mut loc_link = [0i32; NUM_LOCS];
		for loc in 0..NUM_LOCS {
			if is_merchant_loc(loc) {
				loc_link[loc] = 2;
				continue;
			}
			for &si in LOC_SLOTS[loc] {
				if let Some(t) = &self.slots[si] {
					if t.flipped {
						loc_link[loc] += tile_level(t).link;
					}
				}
			}
		}
		for li in 0..NUM_LINKS {
			let o = self.links[li];
			if o < 0 {
				continue;
			}
			for &e in LINKS[li].ends {
				link[o as usize] += loc_link[e];
			}
		}
		for t in self.slots.iter().flatten() {
			if t.flipped {
				industry[t.owner as usize] += tile_level(t).vp;
			}
		}
		EraScore { era: self.era, link, industry }
	}

	fn score_era(&mut self) {
		let sc = self.era_score();
		for i in 0..self.num_players {
			self.players[i].vp += sc.link[i] + sc.industry[i];
		}
		self.era_scores[self.num_era_scores] = sc;
		self.num_era_scores += 1;
	}

	// Ruling 7: VP, then income level, then money; still equal = shared win.
	fn end_game(&mut self) {
		let n = self.num_players;
		let mut vp = [0i32; MAX_P];
		let mut inc = [0i32; MAX_P];
		let mut money = [0i32; MAX_P];
		for p in 0..n {
			vp[p] = self.players[p].vp;
			inc[p] = income_level(self.players[p].income_space);
			money[p] = self.players[p].money;
		}
		let key = |p: usize| (vp[p], inc[p], money[p]);
		// descending by key, then by seat
		let mut ranking: Vec<usize> = (0..n).collect();
		ranking.sort_by(|&a, &b| key(b).cmp(&key(a)).then(a.cmp(&b)));
		let top = ranking[0];
		let mut winners = [0u8; MAX_P];
		let mut nw = 0;
		for &p in &ranking {
			if key(p) == key(top) {
				winners[nw] = p as u8;
				nw += 1;
			}
		}
		let mut shares = [0f64; MAX_P];
		for &w in &winners[..nw] {
			shares[w as usize] = 1.0 / nw as f64;
		}
		let mut rk = [0u8; MAX_P];
		for (i, &p) in ranking.iter().enumerate() {
			rk[i] = p as u8;
		}
		self.over = true;
		self.result = Some(GameResult { vp, income_level: inc, money, ranking: rk, winners, num_winners: nw as u8, shares });
	}
}

// ---------------------------------------------------------------------------
// legal_steps fast path: per-call precomputation. Within one legal_steps call the board is
// fixed, so a build's coal plan depends only on (location, cubes) and its iron plan only on
// the cubes; both are computed once. A rail link's coal plan uses distances from its ends,
// which equal the minimum of the single-location distances over the current links (the new
// link only joins its own ends, which are all starts). The results equal build_core /
// link_core / link2_core / develop_core (checked by the TypeScript differential traces).
// ---------------------------------------------------------------------------

pub struct Fast {
	p: usize,
	pub in_net: [bool; NUM_LOCS],
	pub presence: bool,
	links_left: i32,
	money: i32,
	dist: DistCache,
	// coal plan per location for 1 and 2 cubes (outer None = not computed yet)
	coal: [[Option<Option<ResPlan>>; 2]; NUM_LOCS],
	// iron plan for 0, 1, 2 cubes
	iron: [ResPlan; 3],
}

impl Fast {
	pub fn new(s: &State, p: usize) -> Fast {
		let mut in_net = [false; NUM_LOCS];
		for loc in 0..NUM_LOCS {
			in_net[loc] = s.in_network(p, loc);
		}
		let mut iron = [ResPlan::EMPTY; 3];
		for n in 1..3 {
			let mut taken = [0u8; NUM_SLOTS];
			iron[n] = s.plan_iron(p, n as i32, &mut taken);
		}
		Fast {
			p,
			in_net,
			presence: s.has_presence(p),
			links_left: s.links_left(p),
			money: s.players[p].money,
			dist: DistCache::new(),
			coal: [[None; 2]; NUM_LOCS],
			iron,
		}
	}
}

impl State {
	fn coal_at(&self, f: &mut Fast, loc: usize, n: i32) -> Option<ResPlan> {
		if n == 0 {
			return Some(ResPlan::EMPTY);
		}
		if let Some(r) = f.coal[loc][(n - 1) as usize] {
			return r;
		}
		let dist = f.dist.from(&self.links, loc);
		let mut taken = [0u8; NUM_SLOTS];
		let r = self.plan_coal_dist(f.p, &dist, n, &mut taken);
		f.coal[loc][(n - 1) as usize] = Some(r);
		r
	}

	// distances from all ends of `link` over the current links
	fn link_dist(&self, f: &mut Fast, link: usize) -> [i8; NUM_LOCS] {
		let ends = LINKS[link].ends;
		let mut d = f.dist.from(&self.links, ends[0]);
		for &e in &ends[1..] {
			let o = f.dist.from(&self.links, e);
			for i in 0..NUM_LOCS {
				if o[i] >= 0 && (d[i] < 0 || o[i] < d[i]) {
					d[i] = o[i];
				}
			}
		}
		d
	}

	fn build_fast(&self, f: &mut Fast, slot: usize, ind: usize) -> bool {
		let p = f.p;
		let sd = &SLOTS[slot];
		if (sd.mask >> ind) & 1 == 0 {
			return false;
		}
		let tile = match self.next_tile(p, ind) {
			Some(t) => t,
			None => return false,
		};
		if if self.era == CANAL { !tile.canal } else { !tile.rail } {
			return false;
		}
		if self.era == CANAL {
			for &other in LOC_SLOTS[sd.loc] {
				if other != slot {
					if let Some(t) = &self.slots[other] {
						if t.owner as usize == p {
							return false;
						}
					}
				}
			}
		}
		if let Some(existing) = &self.slots[slot] {
			if existing.ty as usize != ind || tile.level <= existing.level as i32 {
				return false;
			}
			if existing.owner as usize != p {
				if ind != COAL && ind != IRON {
					return false;
				}
				if !self.resource_depleted(ind) {
					return false;
				}
			}
		} else if sd.types.len() > 1 {
			for &other in LOC_SLOTS[sd.loc] {
				let od = &SLOTS[other];
				if other != slot && self.slots[other].is_none() && od.types.len() == 1 && od.types[0] == ind {
					return false;
				}
			}
		}
		let coal = match self.coal_at(f, sd.loc, tile.coal) {
			Some(c) => c,
			None => return false,
		};
		let iron = f.iron[tile.iron as usize];
		tile.cost + coal.cost + iron.cost <= f.money
	}

	fn link_fast(&self, f: &mut Fast, link: usize) -> bool {
		let ld = &LINKS[link];
		if self.links[link] >= 0 {
			return false;
		}
		if if self.era == CANAL { !ld.canal } else { !ld.rail } {
			return false;
		}
		if f.links_left < 1 {
			return false;
		}
		let adjacent = ld.ends.iter().any(|&e| f.in_net[e]);
		if !adjacent && f.presence {
			return false;
		}
		if self.era == CANAL {
			return CANAL_COST <= f.money;
		}
		let dist = self.link_dist(f, link);
		let mut taken = [0u8; NUM_SLOTS];
		match self.plan_coal_dist(f.p, &dist, 1, &mut taken) {
			Some(coal) => RAIL_COST + coal.cost <= f.money,
			None => false,
		}
	}

	fn link2_fast(&self, f: &mut Fast, comp: &[i8; NUM_LOCS], link: usize) -> bool {
		let ld = &LINKS[link];
		if self.links[link] >= 0 || !ld.rail || f.links_left < 1 {
			return false;
		}
		if !ld.ends.iter().any(|&e| f.in_net[e]) {
			return false;
		}
		let dist = self.link_dist(f, link);
		let mut taken = [0u8; NUM_SLOTS];
		let coal = match self.plan_coal_dist(f.p, &dist, 1, &mut taken) {
			Some(c) => c,
			None => return false,
		};
		// ruling 4: brewery beer; an opponent's must connect to the new link, whose component
		// is the union of its ends' components
		let p = f.p;
		let usable = (0..NUM_SLOTS).any(|si| match &self.slots[si] {
			Some(t) if t.ty as usize == BREWERY && t.cubes > 0 => {
				t.owner as usize == p || ld.ends.iter().any(|&e| comp[e] == comp[SLOTS[si].loc])
			}
			_ => false,
		});
		usable && DOUBLE_RAIL_COST - RAIL_COST + coal.cost <= f.money
	}

	fn develop_fast(&self, f: &Fast, ind: usize) -> bool {
		match self.next_tile(f.p, ind) {
			Some(t) if t.dev => f.iron[1].cost <= f.money,
			_ => false,
		}
	}
}
