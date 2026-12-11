// Observation encoding and hidden-information resampling, a port of engine/src/observation.ts.
// Values are computed in f64 in the same order as the TypeScript and rounded to f32 once
// (Float32Array.from), so the vectors are bit-identical.

use crate::data::*;
use crate::game::*;
use crate::rng::{next_u32, shuffle, Rng};

const SEATS: usize = 4;

struct Out<'a> {
	v: &'a mut [f32],
	i: usize,
}

impl<'a> Out<'a> {
	#[inline]
	fn push(&mut self, x: f64) {
		self.v[self.i] = x as f32;
		self.i += 1;
	}
	#[inline]
	fn onehot(&mut self, k: i64, n: usize) {
		for i in 0..n {
			self.push(if i as i64 == k { 1.0 } else { 0.0 });
		}
	}
}

#[inline]
fn bf(x: bool) -> f64 {
	if x {
		1.0
	} else {
		0.0
	}
}

fn public_discards(s: &State, p: usize) -> &[u8] {
	let d = s.players[p].discard.as_slice();
	if s.era == CANAL {
		if d.is_empty() {
			d
		} else {
			&d[1..]
		}
	} else {
		d
	}
}

// in_network(q, loc) for every seat, from one pass over the slots and links
fn networks(s: &State) -> [[bool; NUM_LOCS]; MAX_P] {
	let mut net = [[false; NUM_LOCS]; MAX_P];
	for si in 0..NUM_SLOTS {
		if let Some(t) = &s.slots[si] {
			net[t.owner as usize][SLOTS[si].loc] = true;
		}
	}
	for li in 0..NUM_LINKS {
		let o = s.links[li];
		if o >= 0 {
			for &e in LINKS[li].ends {
				net[o as usize][e] = true;
			}
		}
	}
	net
}

fn encode_base(s: &State, me: usize, out: &mut Out, net: &[[bool; NUM_LOCS]; MAX_P]) {
	let n = s.num_players;
	let rel = |q: usize| ((q + n - me) % n) as i64;
	let mover = s.to_move();

	// --- global ---
	out.push(bf(s.era == RAIL));
	out.push(s.round as f64 / 10.0);
	out.push(bf(s.first_round));
	out.push(s.actions_done as f64);
	out.push(bf(mover == me));
	out.push(s.deck.len() as f64 / 64.0);
	let cards_left = s.deck.len() + s.players[..n].iter().map(|pl| pl.hand.len()).sum::<usize>();
	out.push(cards_left as f64 / 64.0);
	out.push(s.wild_loc_pile as f64 / 4.0);
	out.push(s.wild_ind_pile as f64 / 4.0);
	let pk = if s.shortfall_len > 0 {
		5
	} else {
		match s.pending {
			Pending::None => 0,
			Pending::Rail2 => 1,
			Pending::Dev2 => 2,
			Pending::Sell { .. } => 3,
			Pending::FreeDev { .. } => 4,
		}
	};
	out.onehot(pk, 6);
	out.push(match s.pending {
		Pending::Sell { free_dev } => free_dev as f64 / 2.0,
		Pending::FreeDev { n } => n as f64 / 2.0,
		_ => 0.0,
	});
	out.push(s.coal_market as f64 / 14.0);
	out.push(s.iron_market as f64 / 10.0);
	out.push(coal_price(s.coal_market) as f64 / 8.0);
	out.push(iron_price(s.iron_market) as f64 / 6.0);

	// --- industry spaces ---
	for si in 0..NUM_SLOTS {
		match &s.slots[si] {
			Some(t) => {
				let lv = tile_level(t);
				out.onehot(rel(t.owner as usize), SEATS);
				out.onehot(t.ty as i64, NUM_INDUSTRIES);
				out.push(t.level as f64 / 8.0);
				out.push(bf(t.flipped));
				out.push(t.cubes as f64 / 6.0);
				out.push(lv.vp as f64 / 20.0);
				out.push(lv.link as f64 / 2.0);
				out.push(lv.income as f64 / 7.0);
			}
			None => {
				out.onehot(-1, SEATS);
				out.onehot(-1, NUM_INDUSTRIES);
				for _ in 0..6 {
					out.push(0.0);
				}
			}
		}
	}

	// --- links ---
	for li in 0..NUM_LINKS {
		let o = s.links[li];
		out.onehot(if o >= 0 { rel(o as usize) } else { -1 }, SEATS);
	}

	// --- locations ---
	let comp = components(&s.links);
	let mut merchant_comp = [false; 128];
	for m in MERCHANT_SLOTS.iter() {
		merchant_comp[comp[m.loc] as usize] = true;
	}
	// distance to the nearest coal mine with cubes: one search from all mines (links are
	// undirected, so this equals the minimum over mines of the distance from each location)
	let mut coal_locs = [0usize; NUM_SLOTS];
	let mut ncoal = 0;
	for si in 0..NUM_SLOTS {
		if let Some(t) = &s.slots[si] {
			if t.ty as usize == COAL && t.cubes > 0 {
				coal_locs[ncoal] = SLOTS[si].loc;
				ncoal += 1;
			}
		}
	}
	let coal_dist = distances(&s.links, &coal_locs[..ncoal]);
	for loc in 0..NUM_LOCS {
		for k in 0..SEATS {
			let q = (me + k) % n;
			out.push(bf(k < n && net[q][loc]));
		}
		out.push(bf(merchant_comp[comp[loc] as usize]));
		let best = coal_dist[loc] as i32;
		out.push(if best < 0 { 0.0 } else { 1.0 / (1.0 + best as f64) });
	}

	// --- merchants ---
	for m in 0..NUM_MERCHANT_SLOTS {
		let mt = s.merch_tiles[m];
		out.push(bf(mt >= 0));
		out.push(bf(mt == 0));
		out.push(bf(mt == SELLABLE_MASK));
		for ind in [0, 3, POTTERY] {
			out.push(bf(mt > 0 && (mt >> ind) & 1 == 1 && mt != SELLABLE_MASK));
		}
		out.push(bf(s.merch_beer[m]));
	}

	// --- players, from me around the table ---
	for k in 0..SEATS {
		if k >= n {
			for _ in 0..15 + 5 * NUM_INDUSTRIES {
				out.push(0.0);
			}
			continue;
		}
		let q = (me + k) % n;
		let pl = &s.players[q];
		out.push(1.0);
		out.push(pl.money as f64 / 50.0);
		out.push(income_level(pl.income_space) as f64 / 10.0);
		out.push(pl.income_space as f64 / 99.0);
		out.push(pl.vp as f64 / 100.0);
		out.push(pl.spent as f64 / 50.0);
		out.push(s.links_left(q) as f64 / 14.0);
		out.push(pl.hand.len() as f64 / 8.0);
		out.push(bf(pl.hand.contains(WILD_LOC_CARD as u8)));
		out.push(bf(pl.hand.contains(WILD_IND_CARD as u8)));
		let pos = s.order[..n].iter().position(|&x| x as usize == q).map(|x| x as i64).unwrap_or(-1);
		out.onehot(pos, SEATS);
		out.push(bf(s.shortfall[..s.shortfall_len].contains(&(q as u8))));
		for ind in 0..NUM_INDUSTRIES {
			let stack = MAT[ind];
			let used = pl.mat[ind] as usize;
			let next = stack.get(used).map(|&lv| tile_of(ind, lv));
			out.push((stack.len() as f64 - used as f64) / 11.0);
			out.push(next.map(|t| t.level as f64 / 8.0).unwrap_or(0.0));
			out.push(bf(next.map(|t| if s.era == RAIL { !t.rail } else { !t.canal }).unwrap_or(false)));
			out.push(bf(next.map(|t| !t.dev).unwrap_or(false)));
			out.push(next.map(|t| t.cost as f64 / 24.0).unwrap_or(0.0));
		}
	}

	// --- cards: my hand, public discards, and the unknown pool ---
	let mut mine = [0i32; NUM_CARD_CLASSES];
	for &c in s.players[me].hand.as_slice() {
		mine[CARD_CLASS[c as usize]] += 1;
	}
	let mut discards = [0i32; NUM_CARD_CLASSES];
	for q in 0..n {
		for &c in public_discards(s, q) {
			discards[CARD_CLASS[c as usize]] += 1;
		}
	}
	let mut unknown = [0i32; NUM_CARD_CLASSES];
	for c in 0..WILD_LOC_CARD {
		if CARDS[c].min_players <= n {
			unknown[CARD_CLASS[c]] += 1;
		}
	}
	for i in 0..NUM_CARD_CLASSES {
		unknown[i] = 0.max(unknown[i] - mine[i] - discards[i]);
	}
	for i in 0..NUM_CARD_CLASSES {
		out.push(mine[i] as f64 / 3.0);
	}
	for i in 0..NUM_CARD_CLASSES {
		out.push(discards[i] as f64 / 4.0);
	}
	for i in 0..NUM_CARD_CLASSES {
		out.push(unknown[i] as f64 / 4.0);
	}
}

const EXT_PER_SEAT: usize = 12;

fn encode_ext(s: &State, me: usize, out: &mut Out, net: &[[bool; NUM_LOCS]; MAX_P]) {
	let n = s.num_players;
	let sc = s.era_score();
	let comp = components(&s.links);
	let actions_left = |q: usize| s.players[q].hand.len() as f64 + s.deck.len() as f64 / n as f64;
	let mut projected = [0f64; MAX_P];
	for q in 0..n {
		projected[q] = (s.players[q].vp + sc.link[q] + sc.industry[q]) as f64;
	}
	let mut unflipped = [0i32; MAX_P];
	let mut unflipped_vp = [0i32; MAX_P];
	let mut unflipped_link = [0i32; MAX_P];
	let mut own_beer = [0i32; MAX_P];
	let (mut coal_on_board, mut iron_on_board, mut beer_on_board) = (0i32, 0i32, 0i32);
	for t in s.slots.iter().flatten() {
		if !t.flipped {
			let lv = tile_level(t);
			unflipped[t.owner as usize] += 1;
			unflipped_vp[t.owner as usize] += lv.vp;
			unflipped_link[t.owner as usize] += lv.link;
		}
		match t.ty as usize {
			COAL => coal_on_board += t.cubes as i32,
			IRON => iron_on_board += t.cubes as i32,
			BREWERY => {
				beer_on_board += t.cubes as i32;
				own_beer[t.owner as usize] += t.cubes as i32;
			}
			_ => {}
		}
	}
	for k in 0..SEATS {
		if k >= n {
			for _ in 0..EXT_PER_SEAT {
				out.push(0.0);
			}
			continue;
		}
		let q = (me + k) % n;
		let pl = &s.players[q];
		let mut best_other = -1e9f64;
		for j in 0..n {
			if j != q {
				best_other = best_other.max(projected[j]);
			}
		}
		let mut reach = [false; 128];
		for loc in 0..NUM_LOCS {
			if net[q][loc] {
				reach[comp[loc] as usize] = true;
			}
		}
		let mut coal_in_reach = 0i32;
		let mut other_beer_in_reach = 0i32;
		for si in 0..NUM_SLOTS {
			if let Some(t) = &s.slots[si] {
				if t.cubes > 0 && reach[comp[SLOTS[si].loc] as usize] {
					if t.ty as usize == COAL {
						coal_in_reach += t.cubes as i32;
					} else if t.ty as usize == BREWERY && t.owner as usize != q {
						other_beer_in_reach += t.cubes as i32;
					}
				}
			}
		}
		let left = actions_left(q);
		out.push(sc.link[q] as f64 / 50.0);
		out.push(sc.industry[q] as f64 / 50.0);
		out.push(projected[q] / 150.0);
		out.push((projected[q] - best_other) / 30.0);
		out.push(unflipped[q] as f64 / 8.0);
		out.push(unflipped_vp[q] as f64 / 30.0);
		out.push(unflipped_link[q] as f64 / 10.0);
		out.push(left / 16.0);
		out.push(if s.era == RAIL { (pl.money as f64 / 50.0) * 0f64.max(1.0 - left / 8.0) } else { 0.0 });
		out.push(own_beer[q] as f64 / 10.0);
		out.push(coal_in_reach as f64 / 10.0);
		out.push(other_beer_in_reach as f64 / 10.0);
	}
	out.push(coal_on_board as f64 / 20.0);
	out.push(iron_on_board as f64 / 20.0);
	out.push(beer_on_board as f64 / 10.0);
}

const BEER_PER_SEAT: usize = 6;

// Beer-economy features (layout level 2), as encodeBeer in engine/src/observation.ts.
fn encode_beer(s: &State, me: usize, out: &mut Out, net: &[[bool; NUM_LOCS]; MAX_P]) {
	let n = s.num_players;
	let comp = components(&s.links);
	let mut total_need = 0i32;
	for t in s.slots.iter().flatten() {
		if !t.flipped && is_sellable(t.ty as usize) {
			total_need += tile_level(t).beer;
		}
	}
	for k in 0..SEATS {
		if k >= n {
			for _ in 0..BEER_PER_SEAT {
				out.push(0.0);
			}
			continue;
		}
		let q = (me + k) % n;
		let (mut unsold, mut need, mut sellable_now) = (0i32, 0i32, 0i32);
		for si in 0..NUM_SLOTS {
			if let Some(t) = &s.slots[si] {
				if t.owner as usize == q && !t.flipped && is_sellable(t.ty as usize) {
					unsold += 1;
					need += tile_level(t).beer;
					let mut any = false;
					'm: for m in 0..NUM_MERCHANT_SLOTS {
						for mbeer in [true, false] {
							if s.sell_core(q, si, m, mbeer, &comp).is_some() {
								any = true;
								break 'm;
							}
						}
					}
					if any {
						sellable_now += 1;
					}
				}
			}
		}
		let mut my_beer_comp = [false; 128];
		let (mut my_beer, mut exposed) = (0i32, 0i32);
		for si in 0..NUM_SLOTS {
			if let Some(t) = &s.slots[si] {
				if t.owner as usize == q && t.ty as usize == BREWERY && t.cubes > 0 {
					let c = comp[SLOTS[si].loc];
					my_beer_comp[c as usize] = true;
					my_beer += t.cubes as i32;
					let touched = (0..n).any(|r| r != q && (0..NUM_LOCS).any(|loc| comp[loc] == c && net[r][loc]));
					if touched {
						exposed += t.cubes as i32;
					}
				}
			}
		}
		let mut competing = 0i32;
		for si in 0..NUM_SLOTS {
			if let Some(t) = &s.slots[si] {
				if t.owner as usize != q && !t.flipped && is_sellable(t.ty as usize) && my_beer_comp[comp[SLOTS[si].loc] as usize] {
					competing += tile_level(t).beer;
				}
			}
		}
		let mut reach_beer = my_beer;
		for si in 0..NUM_SLOTS {
			if let Some(t) = &s.slots[si] {
				if t.owner as usize != q && t.ty as usize == BREWERY && t.cubes > 0 {
					let c = comp[SLOTS[si].loc];
					if (0..NUM_LOCS).any(|loc| comp[loc] == c && net[q][loc]) {
						reach_beer += t.cubes as i32;
					}
				}
			}
		}
		out.push(unsold as f64 / 4.0);
		out.push(need as f64 / 6.0);
		out.push(sellable_now as f64 / 4.0);
		out.push(competing as f64 / 6.0);
		out.push(exposed as f64 / 10.0);
		out.push(bf(s.era == RAIL && s.players[q].money >= 15 && reach_beer > 0));
	}
	out.push(total_need as f64 / 20.0);
	out.push(s.merch_beer.iter().filter(|&&b| b).count() as f64 / 9.0);
}

pub fn obs_size(level: u8) -> usize {
	[OBS_SIZE, OBS_EXT_SIZE, OBS_BEER_SIZE][level as usize]
}

pub fn obs_hash(level: u8) -> &'static str {
	[OBS_HASH, OBS_EXT_HASH, OBS_BEER_HASH][level as usize]
}

// Writes the observation of `me` into `buf`: layout level 0 base, 1 extended, 2 extended + beer.
pub fn encode_into(s: &State, me: usize, level: u8, buf: &mut [f32]) {
	let mut out = Out { v: buf, i: 0 };
	let net = networks(s);
	encode_base(s, me, &mut out, &net);
	if level >= 1 {
		encode_ext(s, me, &mut out, &net);
	}
	if level >= 2 {
		encode_beer(s, me, &mut out, &net);
	}
	assert_eq!(out.i, obs_size(level), "observation size");
}

pub fn encode(s: &State, me: usize, level: u8) -> Vec<f32> {
	let mut v = vec![0f32; obs_size(level)];
	encode_into(s, me, level, &mut v);
	v
}

// ---------------------------------------------------------------------------
// Hidden-information resampling
// ---------------------------------------------------------------------------

pub fn determinize(s: &State, me: usize, rng: &mut Rng) -> State {
	let mut d = *s;
	let n = d.num_players;
	let mut pool = [0u8; 128];
	let mut np = 0;
	for &c in d.deck.as_slice() {
		pool[np] = c;
		np += 1;
	}
	for q in 0..n {
		if d.era == CANAL && d.players[q].discard.len() > 0 {
			pool[np] = d.players[q].discard.v[0];
			np += 1;
		}
		if q != me {
			for &c in d.players[q].hand.as_slice() {
				if c as usize != WILD_LOC_CARD && c as usize != WILD_IND_CARD {
					pool[np] = c;
					np += 1;
				}
			}
		}
	}
	// sorted first, so the redraw depends only on what `me` can see (and on rng)
	pool[..np].sort_unstable();
	shuffle(&mut pool[..np], rng);
	for q in 0..n {
		if q == me {
			continue;
		}
		let hl = d.players[q].hand.len();
		for i in 0..hl {
			let c = d.players[q].hand.v[i];
			if c as usize != WILD_LOC_CARD && c as usize != WILD_IND_CARD {
				np -= 1;
				d.players[q].hand.v[i] = pool[np];
			}
		}
	}
	if d.era == CANAL {
		for q in 0..n {
			if d.players[q].discard.len() > 0 {
				np -= 1;
				d.players[q].discard.v[0] = pool[np];
			}
		}
	}
	d.deck.set_from(&pool[..np]);
	let a = next_u32(rng);
	let b = next_u32(rng);
	let c = next_u32(rng);
	let e = next_u32(rng) | 1;
	d.rng = [a, b, c, e];
	d
}
