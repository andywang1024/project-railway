// Same output as engine/tools/rs-trace.ts (without --obs/--det until those are ported).
// Usage: trace <games> <seed> [players] [obs] [det] [src]
//   src: only print, for every chosen step, the sorted state lines of its resource-source outcomes
//   (a JS port prints the same for parity checks)

use brass::game::new_game;
use brass::rng::{rand_int, seed_rng};
use brass::trace::{state_line, step_text};
use std::io::Write;

fn main() {
	let args: Vec<String> = std::env::args().collect();
	let games: u32 = args.get(1).map(|x| x.parse().unwrap()).unwrap_or(20);
	let seed0: u32 = args.get(2).map(|x| x.parse().unwrap()).unwrap_or(1);
	let players: usize = args.get(3).map(|x| x.parse().unwrap()).unwrap_or(4);
	let with_obs = args.iter().any(|a| a == "obs");
	let with_det = args.iter().any(|a| a == "det");
	let with_src = args.iter().any(|a| a == "src");
	let mut outs = Vec::new();
	let stdout = std::io::stdout();
	let mut out = std::io::BufWriter::new(stdout.lock());
	for g in 0..games {
		let seed = seed0 + g;
		let mut s = new_game(players, seed);
		let mut rng = seed_rng(seed.wrapping_mul(7).wrapping_add(1));
		let mut drng = seed_rng(seed.wrapping_mul(11).wrapping_add(3));
		let mut n = 0;
		while !s.over {
			if with_src {
				let legal = s.legal_steps();
				let i = rand_int(&mut rng, legal.len());
				s.source_outcomes(legal[i], &mut outs);
				let mut lines: Vec<String> = outs.iter().map(state_line).collect();
				lines.sort();
				writeln!(out, "g{g} n{n} K {} {}", lines.len(), lines.join("|")).unwrap();
				s.apply_step(legal[i]);
				n += 1;
				continue;
			}
			writeln!(out, "g{g} n{n} S {}", state_line(&s)).unwrap();
			let legal = s.legal_steps();
			writeln!(out, "g{g} n{n} L {}", legal.iter().map(step_text).collect::<Vec<_>>().join(" ")).unwrap();
			if with_obs {
				let f = brass::observation::encode(&s, s.to_move(), 2);
				writeln!(out, "g{g} n{n} O {}", f.iter().map(|x| format!("{:x}", x.to_bits())).collect::<Vec<_>>().join(",")).unwrap();
			}
			if with_det {
				let d = brass::observation::determinize(&s, s.to_move(), &mut drng);
				writeln!(out, "g{g} n{n} D {}", state_line(&d)).unwrap();
			}
			let i = rand_int(&mut rng, legal.len());
			s.apply_step(legal[i]);
			n += 1;
		}
		writeln!(out, "g{g} end {}", state_line(&s)).unwrap();
	}
}
