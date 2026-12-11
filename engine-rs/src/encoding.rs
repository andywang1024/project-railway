// Action encoding, a port of engine/src/encoding.ts: a step's flat policy indices and the
// search-tree edge key, computed without allocating.

use crate::data::*;
use crate::game::Step;

const LAYER_TYPE: usize = 0;
const LAYER_CARD: usize = 1;
const LAYER_BUILD: usize = 2;
const LAYER_LINK: usize = 3;
const LAYER_INDUSTRY: usize = 4;
const LAYER_SLOT: usize = 5;
const LAYER_MERCHANT: usize = 6;

#[inline]
fn flat(layer: usize, index: usize) -> u16 {
	(LAYER_OFFSETS[layer] + index) as u16
}

#[inline]
fn type_index(st: &Step) -> usize {
	// order of STEP_TYPES
	match st {
		Step::Build { .. } => 0,
		Step::Link { .. } => 1,
		Step::Develop { .. } => 2,
		Step::Sell { .. } => 3,
		Step::Loan { .. } => 4,
		Step::Scout { .. } => 5,
		Step::Pass { .. } => 6,
		Step::Link2 { .. } => 7,
		Step::Develop2 { .. } => 8,
		Step::Sell2 { .. } => 9,
		Step::FreeDev { .. } => 10,
		Step::Stop => 11,
		Step::ShortSell { .. } => 12,
	}
}

#[inline]
fn card(c: u8) -> u16 {
	flat(LAYER_CARD, CARD_CLASS[c as usize])
}

#[inline]
fn merchant(m: u8, mbeer: bool) -> u16 {
	flat(LAYER_MERCHANT, m as usize * 2 + mbeer as usize)
}

// The step's flat policy indices (tokens), and how many there are (1..=4).
pub fn flat_tokens(st: &Step) -> ([u16; MAX_TOKENS], usize) {
	let t = flat(LAYER_TYPE, type_index(st));
	let mut o = [0u16; MAX_TOKENS];
	o[0] = t;
	let n = match *st {
		Step::Build { card: c, slot, ind } => {
			let idx = BUILD_INDEX[slot as usize * 8 + ind as usize];
			assert!(idx >= 0, "no build target {slot}/{ind}");
			o[1] = card(c);
			o[2] = flat(LAYER_BUILD, idx as usize);
			3
		}
		Step::Link { card: c, link } => {
			o[1] = card(c);
			o[2] = flat(LAYER_LINK, link as usize);
			3
		}
		Step::Develop { card: c, ind } => {
			o[1] = card(c);
			o[2] = flat(LAYER_INDUSTRY, ind as usize);
			3
		}
		Step::Sell { card: c, slot, merchant: m, mbeer } => {
			o[1] = card(c);
			o[2] = flat(LAYER_SLOT, slot as usize);
			o[3] = merchant(m, mbeer);
			4
		}
		Step::Loan { card: c } | Step::Pass { card: c } => {
			o[1] = card(c);
			2
		}
		Step::Scout { cards } => {
			let mut k = [CARD_CLASS[cards[0] as usize], CARD_CLASS[cards[1] as usize], CARD_CLASS[cards[2] as usize]];
			k.sort_unstable();
			o[1] = flat(LAYER_CARD, k[0]);
			o[2] = flat(LAYER_CARD, k[1]);
			o[3] = flat(LAYER_CARD, k[2]);
			4
		}
		Step::Link2 { link } => {
			o[1] = flat(LAYER_LINK, link as usize);
			2
		}
		Step::Develop2 { ind } | Step::FreeDev { ind } => {
			o[1] = flat(LAYER_INDUSTRY, ind as usize);
			2
		}
		Step::Sell2 { slot, merchant: m, mbeer } => {
			o[1] = flat(LAYER_SLOT, slot as usize);
			o[2] = merchant(m, mbeer);
			3
		}
		Step::ShortSell { slot } => {
			o[1] = flat(LAYER_SLOT, slot as usize);
			2
		}
		Step::Stop => 1,
	};
	(o, n)
}

// A number that identifies a step among the legal steps of any position (stepKey).
#[inline]
pub fn step_key(st: &Step) -> u64 {
	let (t, n) = flat_tokens(st);
	let mut k = 0u64;
	for &f in &t[..n] {
		k = k * (POLICY_SIZE as u64 + 1) + f as u64 + 1;
	}
	k
}
