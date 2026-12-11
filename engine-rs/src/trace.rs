// Canonical text forms shared with engine/tools/rs-trace.ts (differential tests).

use crate::game::{Pending, State, Step};

fn b(x: bool) -> i64 {
	x as i64
}

pub fn state_line(s: &State) -> String {
	let n = s.num_players;
	let mut o: Vec<i64> = vec![n as i64];
	o.extend(s.rng.iter().map(|&x| x as i64));
	o.extend([s.era as i64, s.round as i64, b(s.first_round)]);
	o.extend(s.order[..n].iter().map(|&x| x as i64));
	o.extend([s.turn_pos as i64, s.actions_done as i64]);
	for p in &s.players[..n] {
		o.extend([p.money as i64, p.income_space as i64, p.vp as i64, p.hand.len() as i64]);
		o.extend(p.hand.as_slice().iter().map(|&x| x as i64));
		o.push(p.discard.len() as i64);
		o.extend(p.discard.as_slice().iter().map(|&x| x as i64));
		o.extend(p.mat.iter().map(|&x| x as i64));
		o.push(p.spent as i64);
	}
	for t in &s.slots {
		match t {
			Some(t) => o.extend([t.owner as i64, t.ty as i64, t.level as i64, b(t.flipped), t.cubes as i64]),
			None => o.push(-1),
		}
	}
	o.extend(s.links.iter().map(|&x| x as i64));
	o.extend([s.coal_market as i64, s.iron_market as i64]);
	o.extend(s.merch_tiles.iter().map(|&x| x as i64));
	o.extend(s.merch_beer.iter().map(|&x| b(x)));
	o.push(s.deck.len() as i64);
	o.extend(s.deck.as_slice().iter().map(|&x| x as i64));
	o.extend([s.wild_loc_pile as i64, s.wild_ind_pile as i64]);
	let (pk, pv) = match s.pending {
		Pending::None => (0, 0),
		Pending::Rail2 => (1, 0),
		Pending::Dev2 => (2, 0),
		Pending::Sell { free_dev } => (3, free_dev),
		Pending::FreeDev { n } => (4, n),
	};
	o.extend([pk, pv as i64]);
	o.push(s.shortfall_len as i64);
	o.extend(s.shortfall[..s.shortfall_len].iter().map(|&x| x as i64));
	o.extend([b(s.era_ending), s.num_era_scores as i64]);
	for e in &s.era_scores[..s.num_era_scores] {
		o.push(e.era as i64);
		o.extend(e.link[..n].iter().map(|&x| x as i64));
		o.extend(e.industry[..n].iter().map(|&x| x as i64));
	}
	o.push(b(s.over));
	if let Some(r) = &s.result {
		o.extend(r.vp[..n].iter().map(|&x| x as i64));
		o.extend(r.income_level[..n].iter().map(|&x| x as i64));
		o.extend(r.money[..n].iter().map(|&x| x as i64));
		o.extend(r.ranking[..n].iter().map(|&x| x as i64));
		o.push(r.num_winners as i64);
		o.extend(r.winners[..r.num_winners as usize].iter().map(|&x| x as i64));
	}
	o.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
}

pub fn step_text(st: &Step) -> String {
	match *st {
		Step::Build { card, slot, ind } => format!("B:{card}:{slot}:{ind}"),
		Step::Link { card, link } => format!("L:{card}:{link}"),
		Step::Link2 { link } => format!("L2:{link}"),
		Step::Develop { card, ind } => format!("D:{card}:{ind}"),
		Step::Develop2 { ind } => format!("D2:{ind}"),
		Step::Sell { card, slot, merchant, mbeer } => format!("S:{card}:{slot}:{merchant}:{}", mbeer as u8),
		Step::Sell2 { slot, merchant, mbeer } => format!("S2:{slot}:{merchant}:{}", mbeer as u8),
		Step::FreeDev { ind } => format!("F:{ind}"),
		Step::Loan { card } => format!("N:{card}"),
		Step::Scout { cards } => format!("C:{}:{}:{}", cards[0], cards[1], cards[2]),
		Step::Pass { card } => format!("P:{card}"),
		Step::Stop => "X".to_string(),
		Step::ShortSell { slot } => format!("SS:{slot}"),
	}
}
