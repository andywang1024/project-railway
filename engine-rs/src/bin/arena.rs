// Arena, a drop-in replacement for `node tools/arena.ts` with networks (same games given the
// same network answers, same summary.json keys) plus beer statistics of the candidate and the
// opponents: second rail links, sales and goods left unsold per game.
// Usage: arena --candidate "az:w=...,sims=200,c=0.5" --opponents "az:...;az:..." [--games 600]
//        [--players 4] [--threads 10] [--seed 1] --out DIR [--chunk 25]
//        (--gpu PORT [--parallel 64] | --fake [--fake-base | --fake-beer])
// Resumable: finished chunks (DIR/chunk-NNNN.json) are kept.

use brass::arena::{ArenaNext, ArenaRecord, ArenaTask};
use brass::json;
use brass::selfplay::{fake_eval, js_num, json_str, parse_spec, GpuClient, Player};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone)]
enum Mode {
	Gpu(u16),
	Fake(u8),
}

fn file(out: &Path, c: usize) -> PathBuf {
	out.join(format!("chunk-{c:04}.json"))
}

fn run_worker(chunks: Vec<usize>, chunk_size: usize, seed: i64, n: usize, cand: Player, opps: Vec<Player>, nets: Vec<String>, mode: Mode, parallel: usize, out: PathBuf) {
	if chunks.is_empty() {
		return;
	}
	let queue: Vec<(usize, usize)> = chunks.iter().enumerate().flat_map(|(j, &c)| (0..chunk_size).map(move |g| (j, c * chunk_size + g))).collect();
	let mut results: Vec<(usize, Vec<Option<ArenaRecord>>)> = chunks.iter().map(|_| (chunk_size, (0..chunk_size).map(|_| None).collect())).collect();
	let finish = |j: usize, task: ArenaTask, results: &mut Vec<(usize, Vec<Option<ArenaRecord>>)>| {
		let g = task.index % chunk_size;
		let r = &mut results[j];
		r.1[g] = task.record;
		r.0 -= 1;
		if r.0 == 0 {
			let recs: Vec<String> = r.1.iter().map(|x| x.as_ref().unwrap().to_json()).collect();
			std::fs::write(file(&out, chunks[j]), format!("[{}]", recs.join(","))).expect("write chunk");
			eprint!(".");
		}
	};
	let mut at = 0;
	match mode {
		Mode::Fake(level) => {
			while at < queue.len() {
				let (j, index) = queue[at];
				at += 1;
				let mut task = ArenaTask::new(seed, index, n, cand, &opps);
				let mut next = task.advance(None);
				while let ArenaNext::Need { .. } = next {
					let ev = fake_eval(task.request(), level);
					next = task.advance(Some(ev));
				}
				finish(j, task, &mut results);
			}
		}
		Mode::Gpu(port) => {
			let mut client = GpuClient::open(port, &nets).expect("inference server");
			struct Slot {
				j: usize,
				task: ArenaTask,
				net: usize,
			}
			let start = |at: &mut usize, results: &mut Vec<(usize, Vec<Option<ArenaRecord>>)>| -> Option<Slot> {
				while *at < queue.len() {
					let (j, index) = queue[*at];
					*at += 1;
					let mut task = ArenaTask::new(seed, index, n, cand, &opps);
					match task.advance(None) {
						ArenaNext::Need { net } => return Some(Slot { j, task, net }),
						ArenaNext::Done => finish(j, task, results),
					}
				}
				None
			};
			let mut lanes: [Vec<Slot>; 2] = [Vec::new(), Vec::new()];
			for i in 0..parallel {
				match start(&mut at, &mut results) {
					Some(s) => lanes[i % 2].push(s),
					None => break,
				}
			}
			let groups = |lane: &Vec<Slot>| -> Vec<(usize, Vec<usize>)> {
				let mut g: Vec<(usize, Vec<usize>)> = Vec::new();
				for (i, s) in lane.iter().enumerate() {
					match g.iter_mut().find(|(net, _)| *net == s.net) {
						Some((_, v)) => v.push(i),
						None => g.push((s.net, vec![i])),
					}
				}
				g
			};
			let send = |client: &mut GpuClient, lane: &Vec<Slot>| -> Vec<(usize, Vec<usize>)> {
				let gs = groups(lane);
				for (net, idx) in &gs {
					let states: Vec<_> = idx.iter().map(|&i| lane[i].task.request()).collect();
					client.send(*net, &states).expect("send to inference server");
				}
				gs
			};
			let mut pending: [Option<Vec<(usize, Vec<usize>)>>; 2] = [None, None];
			for k in 0..2 {
				if !lanes[k].is_empty() {
					pending[k] = Some(send(&mut client, &lanes[k]));
				}
			}
			while pending.iter().any(|p| p.is_some()) {
				for k in 0..2 {
					let Some(gs) = pending[k].take() else { continue };
					let lane = std::mem::take(&mut lanes[k]);
					let mut answers: Vec<Option<brass::az::Evaluation>> = (0..lane.len()).map(|_| None).collect();
					for (_, idx) in &gs {
						let states: Vec<_> = idx.iter().map(|&i| lane[i].task.request()).collect();
						let evs = client.recv(&states).expect("answer from inference server");
						for (&i, ev) in idx.iter().zip(evs) {
							answers[i] = Some(ev);
						}
					}
					let mut kept = Vec::with_capacity(lane.len());
					for (mut sl, ev) in lane.into_iter().zip(answers) {
						match sl.task.advance(ev) {
							ArenaNext::Need { net } => {
								sl.net = net;
								kept.push(sl);
							}
							ArenaNext::Done => {
								finish(sl.j, sl.task, &mut results);
								if let Some(fresh) = start(&mut at, &mut results) {
									kept.push(fresh);
								}
							}
						}
					}
					lanes[k] = kept;
					if !lanes[k].is_empty() {
						pending[k] = Some(send(&mut client, &lanes[k]));
					}
				}
			}
		}
	}
}

fn mean_ci(x: &[f64]) -> (f64, f64) {
	let n = x.len() as f64;
	let m = x.iter().sum::<f64>() / n;
	let sd = (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt();
	(m, 1.96 * sd / n.sqrt())
}

fn main() {
	let argv: Vec<String> = std::env::args().skip(1).collect();
	let mut m: HashMap<String, String> = HashMap::new();
	let mut flags: Vec<String> = Vec::new();
	let mut i = 0;
	while i < argv.len() {
		let key = argv[i].trim_start_matches("--").to_string();
		if matches!(key.as_str(), "fake" | "fake-base" | "fake-beer") {
			flags.push(key);
			i += 1;
		} else {
			m.insert(key, argv.get(i + 1).cloned().unwrap_or_default());
			i += 2;
		}
	}
	let get = |k: &str, d: &str| m.get(k).cloned().unwrap_or_else(|| d.to_string());
	let candidate = get("candidate", "");
	let opp_arg = get("opponents", "");
	let opponents: Vec<String> = opp_arg.split(if opp_arg.contains(':') { ';' } else { ',' }).filter(|x| !x.is_empty()).map(String::from).collect();
	let n: usize = get("players", "4").parse().unwrap();
	let chunk: usize = get("chunk", "25").parse().unwrap();
	let games = chunk.max(get("games", "400").parse::<usize>().unwrap());
	let seed: i64 = get("seed", "1").parse().unwrap();
	let threads: usize = get("threads", "10").parse().unwrap();
	let parallel: usize = get("parallel", "64").parse().unwrap();
	let out = PathBuf::from(m.get("out").expect("--out DIR is required"));
	std::fs::create_dir_all(&out).expect("create --out");
	let mode = if flags.iter().any(|f| f == "fake") {
		Mode::Fake(if flags.iter().any(|f| f == "fake-base") { 0 } else if flags.iter().any(|f| f == "fake-beer") { 2 } else { 1 })
	} else {
		Mode::Gpu(get("gpu", "").parse().expect("--gpu PORT (or --fake) is required"))
	};
	// networks numbered like the TypeScript Players: candidate first, then the opponents
	let mut nets: Vec<String> = Vec::new();
	let mut player = |spec: &str| -> Player {
		let s = parse_spec(spec);
		if !nets.contains(&s.w) {
			nets.push(s.w.clone());
		}
		Player { net: nets.iter().position(|x| *x == s.w).unwrap(), opt: s.opt }
	};
	let cand = player(&candidate);
	let opps: Vec<Player> = opponents.iter().map(|x| player(x)).collect();
	let n_chunks = games.div_ceil(chunk);
	let todo: Vec<usize> = (0..n_chunks).filter(|&c| !file(&out, c).exists()).collect();
	let threads = threads.min(todo.len()).max(1);
	println!("arena {}: {} games, {} chunks done, {} threads (rust)", out.display(), n_chunks * chunk, n_chunks - todo.len(), threads);
	let t0 = Instant::now();
	let mut handles = Vec::new();
	for w in 0..threads {
		let mine: Vec<usize> = todo.iter().enumerate().filter(|(i, _)| i % threads == w).map(|(_, &c)| c).collect();
		let (nets, mode, out, opps) = (nets.clone(), mode.clone(), out.clone(), opps.clone());
		handles.push(std::thread::spawn(move || run_worker(mine, chunk, seed, n, cand, opps, nets, mode, parallel, out)));
	}
	for h in handles {
		h.join().expect("worker panicked");
	}
	eprintln!();
	// summary (same keys as tools/arena.ts, plus beer statistics)
	let mut all: Vec<json::Json> = Vec::new();
	for c in 0..n_chunks {
		let text = std::fs::read_to_string(file(&out, c)).expect("chunk");
		all.extend(json::parse(&text).expect("chunk json").arr().iter().cloned());
	}
	let nums = |g: &json::Json, k: &str| -> Vec<f64> { g.get(k).map(|v| v.arr().iter().filter_map(|x| x.num()).collect()).unwrap_or_default() };
	let seat = |g: &json::Json| g.get("seat").and_then(|x| x.num()).unwrap() as usize;
	let share: Vec<f64> = all.iter().map(|g| nums(g, "shares")[seat(g)]).collect();
	let (mean, ci) = mean_ci(&share);
	let margin: Vec<f64> = all.iter().map(|g| { let v = nums(g, "vp"); v[seat(g)] - v.iter().sum::<f64>() / n as f64 }).collect();
	let (mm, mci) = mean_ci(&margin);
	let cand_vp = all.iter().map(|g| nums(g, "vp")[seat(g)]).sum::<f64>() / all.len() as f64;
	let opp_vp = all.iter().map(|g| { let v = nums(g, "vp"); (v.iter().sum::<f64>() - v[seat(g)]) / (n - 1) as f64 }).sum::<f64>() / all.len() as f64;
	let stat = |k: &str, cand_side: bool| -> f64 {
		all.iter().map(|g| { let v = nums(g, k); let s = seat(g); if cand_side { v[s] } else { (v.iter().sum::<f64>() - v[s]) / (n - 1) as f64 } }).sum::<f64>() / all.len() as f64
	};
	let by_seat: Vec<String> = (0..n)
		.map(|k| {
			let gs: Vec<f64> = all.iter().filter(|g| seat(g) == k).map(|g| nums(g, "shares")[k]).collect();
			js_num(((gs.iter().sum::<f64>() / gs.len().max(1) as f64) * 1000.0).round() / 1000.0)
		})
		.collect();
	let baseline = 1.0 / n as f64;
	let verdict = if mean - ci > baseline { "significantly above baseline" } else if mean + ci < baseline { "significantly below baseline" } else { "not significant" };
	let r = |x: f64, d: i32| js_num((x * 10f64.powi(d)).round() / 10f64.powi(d));
	let summary = format!(
		"{{\n \"engine\": \"rust\",\n \"candidate\": {},\n \"opponents\": [{}],\n \"games\": {},\n \"share\": {},\n \"ci95\": {},\n \"baseline\": {},\n \"verdict\": \"{verdict}\",\n \"candidateVp\": {},\n \"opponentVp\": {},\n \"margin\": {},\n \"marginCi95\": {},\n \"shareBySeatIndex\": [{}],\n \"beer\": {{\"candDoubles\": {}, \"oppDoubles\": {}, \"candSells\": {}, \"oppSells\": {}, \"candUnsold\": {}, \"oppUnsold\": {}}},\n \"wallSeconds\": {}\n}}",
		json_str(&candidate),
		opponents.iter().map(|x| json_str(x)).collect::<Vec<_>>().join(", "),
		all.len(),
		r(mean, 4),
		r(ci, 4),
		js_num(baseline),
		r(cand_vp, 1),
		r(opp_vp, 1),
		r(mm, 2),
		r(mci, 2),
		by_seat.join(", "),
		r(stat("doubles", true), 2),
		r(stat("doubles", false), 2),
		r(stat("sells", true), 2),
		r(stat("sells", false), 2),
		r(stat("unsold", true), 3),
		r(stat("unsold", false), 3),
		r(t0.elapsed().as_secs_f64(), 1),
	);
	std::fs::write(out.join("summary.json"), &summary).expect("write summary");
	println!("{summary}");
}
