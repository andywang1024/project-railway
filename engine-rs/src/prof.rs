// Optional section timers (cargo feature "prof"); without the feature `prof!` is the plain expression.
use std::sync::atomic::{AtomicU64, Ordering};

pub const NAMES: [&str; 12] = [
	"determinize", "legal_steps (tree)", "legal_edges", "priors", "select", "apply_step", "backup", "new node", "evaluate (fake/encode)", "record sample",
	"legal_steps (game)", "search start",
];
pub static NS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
pub static CNT: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

#[inline]
pub fn add(k: usize, ns: u64) {
	NS[k].fetch_add(ns, Ordering::Relaxed);
	CNT[k].fetch_add(1, Ordering::Relaxed);
}

pub fn report() {
	let tot: u64 = NS.iter().map(|x| x.load(Ordering::Relaxed)).sum();
	for (i, n) in NAMES.iter().enumerate() {
		let ns = NS[i].load(Ordering::Relaxed);
		let c = CNT[i].load(Ordering::Relaxed).max(1);
		eprintln!("{n:<24} {:6.1}%  {:9.2} us/call  {:10} calls", 100.0 * ns as f64 / tot.max(1) as f64, ns as f64 / c as f64 / 1000.0, c);
	}
	eprintln!("total timed {:.1} s", tot as f64 / 1e9);
}

#[macro_export]
macro_rules! prof {
	($k:expr, $e:expr) => {{
		#[cfg(feature = "prof")]
		let __t = std::time::Instant::now();
		let __r = $e;
		#[cfg(feature = "prof")]
		$crate::prof::add($k, __t.elapsed().as_nanos() as u64);
		__r
	}};
}
