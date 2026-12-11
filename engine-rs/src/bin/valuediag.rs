// Value-head headroom diagnostics (second bottleneck review 2026-11-18, section 2): how far is the
// network's value from the expected outcome of its own play? Plays --positions fresh games with
// the self-play agents (no league seats), keeps one uniformly chosen main-network decision of each
// game, and plays each kept position --conts times to the end, every time from a fresh
// determinization (hidden cards resampled from the mover's view, as the search does), with the
// same agents. Writes one JSON line per position: the network's raw value/margin at the position,
// the search's root value, the source game's actual result and every continuation's result.
// Each line also holds the mover's network input, so the file doubles as a fixed value test set.
// Analysis: ai/diag/value_headroom.py; scoring other networks on it: ai/diag/value_testset.py.
// Usage: valuediag --agent SPEC --fast-agent SPEC [--full-prob 0.25] [--temp-moves 70]
//        --positions 2000 --conts 32 --out FILE.jsonl [--seed 1] [--threads 10] [--parallel 64] --gpu PORT

use brass::game::MAX_P;
use brass::observation::{determinize, encode_into, obs_hash, obs_size};
use brass::records::f32_to_f16;
use brass::rng::{next_u32, seed_rng};
use brass::selfplay::{parse_spec, GameTask, GpuClient, Job, Player, Seats, Snap, TaskNext};
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::Instant;

struct Args {
	agent: String,
	fast_agent: Option<String>,
	full_prob: f64,
	temp_moves: usize,
	positions: usize,
	conts: usize,
	out: String,
	seed: i64,
	threads: usize,
	parallel: usize,
	port: u16,
}

fn parse_args() -> Args {
	let argv: Vec<String> = std::env::args().skip(1).collect();
	let mut m: HashMap<String, String> = HashMap::new();
	let mut i = 0;
	while i < argv.len() {
		m.insert(argv[i].trim_start_matches("--").to_string(), argv.get(i + 1).cloned().unwrap_or_default());
		i += 2;
	}
	let get = |k: &str, d: &str| m.get(k).cloned().unwrap_or_else(|| d.to_string());
	Args {
		agent: m.get("agent").cloned().expect("--agent is required"),
		fast_agent: m.get("fast-agent").cloned(),
		full_prob: get("full-prob", "0.25").parse().unwrap(),
		temp_moves: get("temp-moves", "70").parse().unwrap(),
		positions: get("positions", "2000").parse().unwrap(),
		conts: get("conts", "32").parse().unwrap(),
		out: m.get("out").cloned().expect("--out is required"),
		seed: get("seed", "1").parse().unwrap(),
		threads: get("threads", "10").parse().unwrap(),
		parallel: get("parallel", "64").parse().unwrap(),
		port: get("gpu", "").parse().expect("--gpu PORT is required"),
	}
}

#[derive(Clone, Copy)]
enum Item {
	Source(usize),
	Cont(usize, usize),
}

struct Kept {
	snap: Snap,
	seed: i64,
	game_decisions: usize,
	shares: Vec<f64>,
	vp: Vec<i32>,
	results: Vec<(Vec<f64>, Vec<i32>)>,
}

fn arr_f(x: &[f64]) -> String {
	format!("[{}]", x.iter().map(|v| format!("{:.5}", v)).collect::<Vec<_>>().join(","))
}

fn arr_i(x: &[i32]) -> String {
	format!("[{}]", x.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","))
}

// The mover's network input at the position, as the inference server gets it (f16, little
// endian, hex), so any later network can be scored on the same positions (ai/diag/value_testset.py).
fn obs_hex(s: &brass::game::State, me: usize, ext: u8) -> String {
	let mut obs = vec![0f32; obs_size(ext)];
	encode_into(s, me, ext, &mut obs);
	let mut h = String::with_capacity(obs.len() * 4);
	for x in obs {
		for b in f32_to_f16(x).to_le_bytes() {
			h.push_str(&format!("{b:02x}"));
		}
	}
	h
}

fn line(pos: usize, k: &Kept, n: usize, ext: u8) -> String {
	let s = &k.snap;
	let conts = k.results.iter().map(|(sh, _)| arr_f(sh)).collect::<Vec<_>>().join(",");
	let cont_vp = k.results.iter().map(|(_, vp)| arr_i(vp)).collect::<Vec<_>>().join(",");
	format!(
		"{{\"pos\":{pos},\"seed\":{},\"me\":{},\"decision\":{},\"gameDecisions\":{},\"era\":{},\"round\":{},\"full\":{},\"net\":{},\"netAux\":{},\"root\":{},\"actual\":{},\"actualVp\":{},\"cont\":[{conts}],\"contVp\":[{cont_vp}],\"obsHash\":\"{}\",\"obs\":\"{}\"}}",
		k.seed,
		s.me,
		s.decisions,
		k.game_decisions,
		s.s.era,
		s.s.round,
		s.full,
		arr_f(&s.net_value[..n]),
		arr_f(&s.net_aux[..n]),
		arr_f(&s.root_value[..n]),
		arr_f(&k.shares),
		arr_i(&k.vp),
		obs_hash(ext),
		obs_hex(&s.s, s.me, ext),
	)
}

#[allow(clippy::too_many_arguments)]
fn run_worker(w: usize, args: Arc<Args>, job: Job, seats: Seats, nets: Vec<String>, out: Arc<Mutex<std::fs::File>>, done: Arc<Mutex<usize>>, t0: Instant) {
	let mut queue: VecDeque<Item> = (0..args.positions).filter(|p| p % args.threads == w).map(Item::Source).collect();
	if queue.is_empty() {
		return;
	}
	let conts = args.conts;
	let n = job.players;
	let mut kept: HashMap<usize, Kept> = HashMap::new();
	let mut client = GpuClient::open(args.port, &nets).expect("inference server");

	struct Slot {
		item: Item,
		task: GameTask,
		net: usize,
	}
	let make = |item: Item, kept: &HashMap<usize, Kept>| -> GameTask {
		match item {
			Item::Source(pos) => {
				let mut t = GameTask::new(&job, &seats, pos);
				t.snaps = Some(Vec::with_capacity(256));
				t
			}
			Item::Cont(pos, k) => {
				let snap = &kept[&pos].snap;
				let seed = args.seed * 1_000_000 + 100_000 + (pos * conts + k) as i64;
				let mut drng = seed_rng((seed * 29 + 11) as u32);
				let d = determinize(&snap.s, snap.me, &mut drng);
				GameTask::from_state(&job, &seats, k, seed, d, snap.decisions)
			}
		}
	};
	let finish = |item: Item, mut task: GameTask, kept: &mut HashMap<usize, Kept>, queue: &mut VecDeque<Item>| {
		let stat = task.stat.take().unwrap();
		match item {
			Item::Source(pos) => {
				let mut snaps = task.snaps.take().unwrap();
				if snaps.is_empty() {
					return;
				}
				let mut r = seed_rng((args.seed * 1_000_003 + pos as i64 * 7 + 1) as u32);
				let i = (next_u32(&mut r) as usize) % snaps.len();
				let snap = snaps.swap_remove(i);
				kept.insert(pos, Kept { snap, seed: stat.seed, game_decisions: stat.decisions, shares: stat.shares, vp: stat.vp, results: Vec::with_capacity(conts) });
				for k in 0..conts {
					queue.push_back(Item::Cont(pos, k));
				}
			}
			Item::Cont(pos, _) => {
				let kp = kept.get_mut(&pos).unwrap();
				kp.results.push((stat.shares, stat.vp));
				if kp.results.len() == conts {
					let kp = kept.remove(&pos).unwrap();
					let text = line(pos, &kp, n, seats.ext);
					let mut f = out.lock().unwrap();
					writeln!(f, "{text}").expect("write --out");
					f.flush().ok();
					drop(f);
					let mut d = done.lock().unwrap();
					*d += 1;
					let min = t0.elapsed().as_secs_f64() / 60.0;
					eprint!("\r{}/{} positions, {:.1} min   ", *d, args.positions, min);
				}
			}
		}
	};
	let start = |queue: &mut VecDeque<Item>, kept: &mut HashMap<usize, Kept>| -> Option<Slot> {
		while let Some(item) = queue.pop_front() {
			let mut task = make(item, kept);
			match task.advance(&seats, None) {
				TaskNext::Need { net } => return Some(Slot { item, task, net }),
				TaskNext::Done => finish(item, task, kept, queue),
			}
		}
		None
	};

	let mut lanes: [Vec<Slot>; 2] = [Vec::new(), Vec::new()];
	for i in 0..args.parallel {
		match start(&mut queue, &mut kept) {
			Some(s) => lanes[i % 2].push(s),
			None => break,
		}
	}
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
			let mut next_lane = Vec::with_capacity(lane.len());
			for (mut sl, ev) in lane.into_iter().zip(answers) {
				match sl.task.advance(&seats, ev) {
					TaskNext::Need { net } => {
						sl.net = net;
						next_lane.push(sl);
					}
					TaskNext::Done => {
						finish(sl.item, sl.task, &mut kept, &mut queue);
						if let Some(fresh) = start(&mut queue, &mut kept) {
							next_lane.push(fresh);
						}
					}
				}
			}
			// a lane that ran dry while the other lane's sources queued continuations refills here
			while next_lane.len() < args.parallel / 2 {
				match start(&mut queue, &mut kept) {
					Some(s) => next_lane.push(s),
					None => break,
				}
			}
			lanes[k] = next_lane;
			if !lanes[k].is_empty() {
				pending[k] = Some(send(&mut client, &lanes[k]));
			}
		}
	}
}

fn main() {
	let args = Arc::new(parse_args());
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
	let ext = GpuClient::open(args.port, &nets).expect("inference server").ext[full.net];
	let job = Job {
		chunk: 0,
		full_prob: args.full_prob,
		fast_record: 0.0,
		temp_moves: args.temp_moves,
		players: 4,
		seed: args.seed,
		chunk_size: args.positions,
		league_prob: 0.0,
		league_seats: 0,
		league_weights: None,
		league_specs: Vec::new(),
	};
	assert!(MAX_P >= job.players);
	let out = Arc::new(Mutex::new(std::fs::File::create(&args.out).expect("create --out")));
	println!("valuediag {}: {} positions x {} continuations, {} threads -> {}", args.agent, args.positions, args.conts, args.threads, args.out);
	let t0 = Instant::now();
	let done = Arc::new(Mutex::new(0usize));
	let mut handles = Vec::new();
	for w in 0..args.threads {
		let seats = Seats { full, fast, league: Vec::new(), ext };
		let (args, job, nets, out, done) = (args.clone(), job.clone(), nets.clone(), out.clone(), done.clone());
		handles.push(std::thread::spawn(move || run_worker(w, args, job, seats, nets, out, done, t0)));
	}
	for h in handles {
		h.join().expect("worker panicked");
	}
	eprintln!();
	println!("done: {} positions in {:.1} min", *done.lock().unwrap(), t0.elapsed().as_secs_f64() / 60.0);
}
