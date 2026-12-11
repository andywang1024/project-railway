// Self-play data for training, a drop-in replacement for `node tools/selfplay.ts` (same
// arguments, same chunk files and meta.json, byte-identical records given the same network
// answers). Networks are evaluated by ai/infer_server.py (--gpu PORT) or, for parity tests,
// by a deterministic fake network (--fake).
// Usage: selfplay --agent "az:w=...,sims=200,noise=10,c=0.5" [--fast-agent SPEC --full-prob 0.25]
//        [--fast-record 1] [--temp-moves 20] [--games 1000] --out DIR [--seed 100] [--players 4]
//        [--threads 10] [--chunk 10] [--league "specA;specB" --league-prob 0.3] [--league-seats k]
//        [--league-weights "w1;w2"] (--gpu PORT [--parallel 64] | --fake [--fake-base])
// League agents must be az:... networks (mcts baselines are not ported).

use brass::json;
use brass::records::RecordWriter;
use brass::selfplay::{fake_eval, js_num, json_str, GameStat, GameTask, GpuClient, Job, Player, Seats, TaskNext};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use brass::selfplay::parse_spec;

#[derive(Clone)]
enum Mode {
	Gpu(u16),
	Fake(u8),
}

struct Args {
	agent: String,
	fast_agent: Option<String>,
	full_prob: f64,
	fast_record: f64,
	temp_moves: usize,
	games: usize,
	out: PathBuf,
	seed: i64,
	players: usize,
	threads: usize,
	chunk: usize,
	league: Vec<String>,
	league_prob: f64,
	league_seats: usize,
	league_weights: Option<Vec<f64>>,
	parallel: usize,
	mode: Mode,
}

fn parse_args() -> Args {
	let argv: Vec<String> = std::env::args().skip(1).collect();
	let mut m: HashMap<String, String> = HashMap::new();
	let mut flags: Vec<String> = Vec::new();
	let mut i = 0;
	while i < argv.len() {
		let a = &argv[i];
		let key = a.trim_start_matches("--").to_string();
		if matches!(key.as_str(), "fake" | "fake-base" | "fake-beer" | "quick") {
			flags.push(key);
			i += 1;
		} else {
			m.insert(key, argv.get(i + 1).cloned().unwrap_or_default());
			i += 2;
		}
	}
	let get = |k: &str, d: &str| m.get(k).cloned().unwrap_or_else(|| d.to_string());
	let league: Vec<String> = get("league", "").split(';').filter(|x| !x.is_empty()).map(String::from).collect();
	let lw = get("league-weights", "");
	let league_weights = if lw.is_empty() { None } else { Some(lw.split(';').map(|x| x.parse::<f64>().expect("league weight")).collect::<Vec<_>>()) };
	if let Some(w) = &league_weights {
		assert!(w.len() == league.len() && w.iter().all(|&x| x >= 0.0) && w.iter().any(|&x| x > 0.0), "--league-weights needs one weight >= 0 per league agent, not all 0");
	}
	let mode = if flags.iter().any(|f| f == "fake") {
		Mode::Fake(if flags.iter().any(|f| f == "fake-base") { 0 } else if flags.iter().any(|f| f == "fake-beer") { 2 } else { 1 })
	} else {
		Mode::Gpu(get("gpu", "").parse().expect("--gpu PORT (or --fake) is required"))
	};
	let chunk: usize = get("chunk", "10").parse().unwrap();
	let quick = flags.iter().any(|f| f == "quick");
	let games_arg: f64 = get("games", "100").parse().unwrap();
	let games = (chunk as f64).max((games_arg / if quick { 10.0 } else { 1.0 }).round()) as usize;
	Args {
		agent: get("agent", ""),
		fast_agent: m.get("fast-agent").cloned(),
		full_prob: get("full-prob", "0.25").parse().unwrap(),
		fast_record: get("fast-record", "0").parse().unwrap(),
		temp_moves: get("temp-moves", "20").parse().unwrap(),
		games,
		out: PathBuf::from(m.get("out").expect("--out is required")),
		seed: get("seed", "100").parse().unwrap(),
		players: get("players", "4").parse().unwrap(),
		threads: get("threads", "10").parse().unwrap(),
		chunk,
		league,
		league_prob: get("league-prob", "0").parse().unwrap(),
		league_seats: get("league-seats", "0").parse().unwrap(),
		league_weights,
		parallel: get("parallel", "64").parse().unwrap(),
		mode,
	}
}

// Networks in the order the TypeScript Players numbers them: full, fast, league.
fn players(args: &Args) -> (Vec<String>, Player, Option<Player>, Vec<Player>) {
	let mut nets: Vec<String> = Vec::new();
	let mut player = |spec: &str| -> Player {
		let s = parse_spec(spec);
		if !nets.contains(&s.w) {
			nets.push(s.w.clone());
		}
		Player { net: nets.iter().position(|x| *x == s.w).unwrap(), opt: s.opt }
	};
	let full = player(&args.agent);
	let fast = args.fast_agent.as_deref().map(&mut player);
	let league = args.league.iter().map(|x| player(x)).collect();
	(nets, full, fast, league)
}

struct ChunkResult {
	left: usize,
	games: Vec<Option<(RecordWriter, GameStat)>>,
}

fn file(out: &Path, c: usize, ext: &str) -> PathBuf {
	out.join(format!("chunk-{c:04}.{ext}"))
}

fn report(out: &Path, chunk: usize, ext: u8, games: Vec<Option<(RecordWriter, GameStat)>>) -> usize {
	let mut all = RecordWriter::new(ext);
	let mut stats = Vec::new();
	for x in games {
		let (w, s) = x.unwrap();
		all.absorb(w);
		stats.push(s.to_json());
	}
	std::fs::write(file(out, chunk, "bin"), all.to_bytes()).expect("write chunk");
	// the stats file marks the chunk as done, so write it last
	std::fs::write(file(out, chunk, "json"), format!("[{}]", stats.join(","))).expect("write chunk stats");
	stats.len()
}

fn run_worker(jobs: Vec<Job>, seats: Seats, nets: Vec<String>, mode: Mode, parallel: usize, out: PathBuf, done: Arc<Mutex<usize>>, t0: Instant, total_chunks: usize) {
	if jobs.is_empty() {
		return;
	}
	let mut results: Vec<ChunkResult> = jobs.iter().map(|j| ChunkResult { left: j.chunk_size, games: (0..j.chunk_size).map(|_| None).collect() }).collect();
	let queue: Vec<(usize, usize)> = jobs.iter().enumerate().flat_map(|(j, job)| (0..job.chunk_size).map(move |g| (j, g))).collect();
	let mut at = 0;
	let ext = seats.ext;
	let mut finish = |j: usize, task: GameTask, results: &mut Vec<ChunkResult>| {
		let g = task.g;
		let stat = task.stat.unwrap();
		let r = &mut results[j];
		r.games[g] = Some((task.writer, stat));
		r.left -= 1;
		if r.left == 0 {
			let games = std::mem::take(&mut r.games);
			report(&out, jobs[j].chunk, ext, games);
			let mut d = done.lock().unwrap();
			*d += 1;
			let min = t0.elapsed().as_secs_f64() / 60.0;
			eprint!("\r{}/{} chunks, {:.0} games/min   ", *d, total_chunks, (*d * jobs[j].chunk_size) as f64 / min);
		}
	};
	match mode {
		Mode::Fake(fext) => {
			while at < queue.len() {
				let (j, g) = queue[at];
				at += 1;
				let mut task = GameTask::new(&jobs[j], &seats, g);
				let mut next = task.advance(&seats, None);
				while let TaskNext::Need { .. } = next {
					let ev = brass::prof!(8, fake_eval(task.request(), fext));
					next = task.advance(&seats, Some(ev));
				}
				finish(j, task, &mut results);
			}
		}
		Mode::Gpu(port) => {
			let mut client = GpuClient::open(port, &nets).expect("inference server");
			struct Slot {
				j: usize,
				task: GameTask,
				net: usize,
			}
			let mut start = |at: &mut usize, results: &mut Vec<ChunkResult>| -> Option<Slot> {
				while *at < queue.len() {
					let (j, g) = queue[*at];
					*at += 1;
					let mut task = GameTask::new(&jobs[j], &seats, g);
					match task.advance(&seats, None) {
						TaskNext::Need { net } => return Some(Slot { j, task, net }),
						TaskNext::Done => finish(j, task, results),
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
			// requests of a lane, grouped by network in order of first appearance
			let groups = |lane: &Vec<Slot>| -> Vec<(usize, Vec<usize>)> {
				let mut g: Vec<(usize, Vec<usize>)> = Vec::new();
				for (i, s) in lane.iter().enumerate() {
					match g.iter_mut().find(|(n, _)| *n == s.net) {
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
			// BRASS_PROF=1: report how much of the thread's time went into waiting for answers
			let prof = std::env::var("BRASS_PROF").is_ok();
			let (mut wait, mut sent_states, mut requests) = (std::time::Duration::ZERO, 0usize, 0usize);
			let started = Instant::now();
			while pending.iter().any(|p| p.is_some()) {
				for k in 0..2 {
					let Some(gs) = pending[k].take() else { continue };
					let lane = std::mem::take(&mut lanes[k]);
					let mut answers: Vec<Option<brass::az::Evaluation>> = (0..lane.len()).map(|_| None).collect();
					for (_, idx) in &gs {
						let states: Vec<_> = idx.iter().map(|&i| lane[i].task.request()).collect();
						let tw = Instant::now();
						let evs = client.recv(&states).expect("answer from inference server");
						wait += tw.elapsed();
						sent_states += states.len();
						requests += 1;
						for (&i, ev) in idx.iter().zip(evs) {
							answers[i] = Some(ev);
						}
					}
					let mut kept = Vec::with_capacity(lane.len());
					for (mut sl, ev) in lane.into_iter().zip(answers) {
						match sl.task.advance(&seats, ev) {
							TaskNext::Need { net } => {
								sl.net = net;
								kept.push(sl);
							}
							TaskNext::Done => {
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
			if prof {
				let total = started.elapsed().as_secs_f64();
				eprintln!(
					"\n[prof] thread: {:.1} s, waiting for answers {:.1} s ({:.0}%), {} requests, {:.1} states/request",
					total,
					wait.as_secs_f64(),
					100.0 * wait.as_secs_f64() / total,
					requests,
					sent_states as f64 / requests.max(1) as f64
				);
			}
		}
	}
}

fn main() {
	let args = parse_args();
	std::fs::create_dir_all(&args.out).expect("create --out");
	let n_chunks = args.games.div_ceil(args.chunk);
	let (nets, full, fast, league) = players(&args);
	let ext = match args.mode {
		Mode::Fake(e) => e,
		Mode::Gpu(port) => {
			let c = GpuClient::open(port, &nets).expect("inference server");
			c.ext[full.net]
		}
	};
	let mut todo = Vec::new();
	for c in 0..n_chunks {
		if !file(&args.out, c, "json").exists() {
			todo.push(Job {
				chunk: c,
				full_prob: args.full_prob,
				fast_record: args.fast_record,
				temp_moves: args.temp_moves,
				players: args.players,
				seed: args.seed,
				chunk_size: args.chunk,
				league_prob: args.league_prob,
				league_seats: args.league_seats,
				league_weights: args.league_weights.clone(),
				league_specs: args.league.clone(),
			});
		}
	}
	let threads = args.threads.min(todo.len()).max(1);
	println!("selfplay {} -> {}: {} games, {} chunks done, {} threads (rust)", args.agent, args.out.display(), n_chunks * args.chunk, n_chunks - todo.len(), threads);
	let t0 = Instant::now();
	let done = Arc::new(Mutex::new(0usize));
	let total = todo.len();
	let mut handles = Vec::new();
	for w in 0..threads {
		let mine: Vec<Job> = todo.iter().enumerate().filter(|(i, _)| i % threads == w).map(|(_, j)| j.clone()).collect();
		let seats = Seats { full, fast, league: league.clone(), ext };
		let (nets, mode, out, done) = (nets.clone(), args.mode.clone(), args.out.clone(), done.clone());
		let parallel = args.parallel;
		handles.push(std::thread::spawn(move || run_worker(mine, seats, nets, mode, parallel, out, done, t0, total)));
	}
	for h in handles {
		h.join().expect("worker panicked");
	}
	eprintln!();
	write_meta(&args, n_chunks, t0);
	#[cfg(feature = "prof")]
	brass::prof::report();
}

fn write_meta(args: &Args, n_chunks: usize, t0: Instant) {
	let mut all: Vec<json::Json> = Vec::new();
	for c in 0..n_chunks {
		let text = std::fs::read_to_string(file(&args.out, c, "json")).expect("chunk stats");
		all.extend(json::parse(&text).expect("chunk stats json").arr().iter().cloned());
	}
	let n = all.len() as f64;
	let num = |g: &json::Json, k: &str| g.get(k).and_then(|x| x.num()).unwrap_or(0.0);
	let vps = |g: &json::Json| g.get("vp").map(|v| v.arr().iter().filter_map(|x| x.num()).collect::<Vec<_>>()).unwrap_or_default();
	let shares = |g: &json::Json| g.get("shares").map(|v| v.arr().iter().filter_map(|x| x.num()).collect::<Vec<_>>()).unwrap_or_default();
	let samples: f64 = all.iter().map(|g| num(g, "samples")).sum();
	let value_samples: f64 = all.iter().map(|g| num(g, "valueSamples")).sum();
	let avg_vp = all.iter().map(|g| { let v = vps(g); v.iter().sum::<f64>() / v.len() as f64 }).sum::<f64>() / n;
	let winner_vp = all.iter().map(|g| vps(g).into_iter().fold(f64::MIN, f64::max)).sum::<f64>() / n;
	let decisions = all.iter().map(|g| num(g, "decisions")).sum::<f64>() / n;
	let sec = all.iter().map(|g| num(g, "ms")).sum::<f64>() / n / 1000.0;
	let league_games: Vec<&json::Json> = all.iter().filter(|g| g.get("league").is_some()).collect();
	let mut seat_shares = Vec::new();
	// per league agent: games, seats, its seat share and the network's seat share
	let mut acc: Vec<(String, f64, f64, f64, f64, f64)> = Vec::new();
	for g in &league_games {
		let sh = shares(g);
		let lg = g.get("league").unwrap().entries();
		let league_seats: Vec<usize> = lg.iter().map(|(q, _)| q.parse().unwrap()).collect();
		for &q in &league_seats {
			seat_shares.push(sh[q]);
		}
		let net_seats: Vec<usize> = (0..sh.len()).filter(|q| !league_seats.contains(q)).collect();
		let net_share: f64 = net_seats.iter().map(|&q| sh[q]).sum();
		let mut specs: Vec<String> = Vec::new();
		for (_, s) in lg {
			let s = s.str().unwrap().to_string();
			if !specs.contains(&s) {
				specs.push(s);
			}
		}
		for spec in specs {
			let mine: Vec<usize> = lg.iter().filter(|(_, s)| s.str() == Some(&spec)).map(|(q, _)| q.parse().unwrap()).collect();
			let i = match acc.iter().position(|a| a.0 == spec) {
				Some(i) => i,
				None => {
					acc.push((spec.clone(), 0.0, 0.0, 0.0, 0.0, 0.0));
					acc.len() - 1
				}
			};
			let a = &mut acc[i];
			a.1 += 1.0;
			a.2 += mine.len() as f64;
			a.3 += mine.iter().map(|&q| sh[q]).sum::<f64>();
			a.4 += net_seats.len() as f64;
			a.5 += net_share;
		}
	}
	let r = |x: f64, d: i32| js_num((x * 10f64.powi(d)).round() / 10f64.powi(d));
	let league_seat_share = if seat_shares.is_empty() { "null".to_string() } else { r(seat_shares.iter().sum::<f64>() / seat_shares.len() as f64, 3) };
	let stats = acc
		.iter()
		.map(|a| {
			format!(
				"{}: {{\"games\": {}, \"seats\": {}, \"seatShare\": {}, \"netSeatShare\": {}}}",
				json_str(&a.0),
				a.1,
				a.2,
				r(a.3 / a.2, 4),
				if a.4 > 0.0 { r(a.5 / a.4, 4) } else { "null".into() }
			)
		})
		.collect::<Vec<_>>()
		.join(", ");
	let mut extra = String::new();
	if args.league_seats > 0 {
		extra += &format!(",\n \"leagueSeats\": {}", args.league_seats);
	}
	if let Some(w) = &args.league_weights {
		extra += &format!(",\n \"leagueWeights\": [{}]", w.iter().map(|x| js_num(*x)).collect::<Vec<_>>().join(", "));
	}
	let meta = format!(
		"{{\n \"engine\": \"rust\",\n \"agent\": {},\n \"fastAgent\": {},\n \"fullProb\": {},\n \"players\": {},\n \"seed\": {},\n \"games\": {},\n \"chunks\": {},\n \"samples\": {},\n \"valueOnlySamples\": {},\n \"fastRecord\": {},\n \"avgVp\": {},\n \"winnerVp\": {},\n \"decisionsPerGame\": {},\n \"secPerGameThread\": {},\n \"wallSeconds\": {},\n \"league\": [{}],\n \"leagueProb\": {},\n \"leagueGames\": {},\n \"leagueSeatShare\": {}{extra},\n \"leagueStats\": {{{stats}}}\n}}",
		json_str(&args.agent),
		args.fast_agent.as_deref().map(json_str).unwrap_or("null".into()),
		js_num(if args.fast_agent.is_some() { args.full_prob } else { 1.0 }),
		args.players,
		args.seed,
		all.len(),
		n_chunks,
		samples,
		value_samples,
		js_num(args.fast_record),
		r(avg_vp, 1),
		r(winner_vp, 1),
		r(decisions, 1),
		r(sec, 2),
		r(t0.elapsed().as_secs_f64(), 1),
		args.league.iter().map(|x| json_str(x)).collect::<Vec<_>>().join(", "),
		js_num(args.league_prob),
		league_games.len(),
		league_seat_share,
	);
	std::fs::write(args.out.join("meta.json"), &meta).expect("write meta.json");
	println!("{meta}");
}
