// Per-operation costs on positions from random games (single thread).
use brass::encoding::step_key;
use brass::game::new_game;
use brass::observation::{determinize, encode_into};
use brass::rng::{rand_int, seed_rng};
use std::time::Instant;

fn main() {
	let mut positions = Vec::new();
	for g in 0..200u32 {
		let mut s = new_game(4, 9000 + g);
		let mut rng = seed_rng(g * 3 + 1);
		let mut n = 0;
		while !s.over {
			if n % 5 == 0 {
				positions.push(s);
			}
			let l = s.legal_steps();
			s.apply_step(l[rand_int(&mut rng, l.len())]);
			n += 1;
		}
	}
	let reps = 3;
	let time = |name: &str, f: &mut dyn FnMut(&brass::game::State) -> usize| {
		let t = Instant::now();
		let mut acc = 0usize;
		for _ in 0..reps {
			for s in &positions {
				acc = acc.wrapping_add(f(s));
			}
		}
		let us = t.elapsed().as_secs_f64() * 1e6 / (reps * positions.len()) as f64;
		println!("{name:<28} {us:8.2} us/position   ({acc})");
	};
	println!("{} positions", positions.len());
	let mut buf = Vec::new();
	time("legal_steps", &mut |s| {
		s.legal_steps_into(&mut buf);
		buf.len()
	});
	time("clone (copy)", &mut |s| {
		let d = *s;
		d.round as usize
	});
	let mut rng = seed_rng(5);
	time("determinize", &mut |s| determinize(s, s.to_move(), &mut rng).deck.len());
	let mut obs = vec![0f32; brass::data::OBS_EXT_SIZE];
	time("encode ext", &mut |s| {
		encode_into(s, s.to_move(), 1, &mut obs);
		obs[3] as usize
	});
	time("step_key x legal", &mut |s| {
		s.legal_steps_into(&mut buf);
		buf.iter().map(|st| step_key(st) as usize).fold(0, usize::wrapping_add)
	});
	time("apply first legal", &mut |s| {
		s.legal_steps_into(&mut buf);
		let mut d = *s;
		d.apply_step(buf[0]);
		d.round as usize
	});
	println!("state size {} bytes", std::mem::size_of::<brass::game::State>());
}
