#!/usr/bin/env bash
# Differential tests of the Rust engine against the TypeScript engine (run from engine-rs/ after
# `cargo build --release`). Every line must say SAME / IDENTICAL.
# Usage: bash parity.sh [scratch dir]
set -u
cd "$(dirname "$0")/.."
OUT=${1:-${TMPDIR:-/tmp}/brass-parity}
mkdir -p "$OUT"
W=$(cygpath -w "$OUT" 2>/dev/null || echo "$OUT")
T=engine-rs/target/release/trace
SP=engine-rs/target/release/selfplay
for p in 4 3 2; do
	a=$(cd engine && node tools/rs-trace.ts --games 2000 --seed 1000 --players $p | sha256sum | cut -c1-16)
	b=$($T 2000 1000 $p | tr -d '\r' | sha256sum | cut -c1-16)
	echo "rules ${p}p 2000 games: $([ "$a" = "$b" ] && echo SAME || echo DIFF)"
done
for p in 4 3 2; do
	a=$(cd engine && node tools/rs-trace.ts --games 40 --seed 77 --players $p --obs --det | sha256sum | cut -c1-16)
	b=$($T 40 77 $p obs det | tr -d '\r' | sha256sum | cut -c1-16)
	echo "obs+det ${p}p 40 games: $([ "$a" = "$b" ] && echo SAME || echo DIFF)"
done
A='az:w=x,sims=100,c=0.5'
F='az:w=x,sims=25,c=0.5'
L='az:w=y,sims=20,c=0.5;az:w=z,sims=30'
run() {
	name=$1
	shift
	rm -rf "$OUT/ts-$name" "$OUT/rs-$name"
	(cd engine && node tools/rs-selfplay-ref.ts "$@" --out "$W/ts-$name" >/dev/null)
	$SP "$@" --threads 4 --fake --out "$W/rs-$name" >/dev/null 2>&1
	ok=1
	for f in "$OUT/ts-$name"/*.bin; do cmp -s "$f" "$OUT/rs-$name/$(basename "$f")" || ok=0; done
	echo "selfplay $name: $(ls "$OUT/ts-$name"/*.bin | wc -l) chunks $([ $ok = 1 ] && echo IDENTICAL || echo DIFFERENT)"
}
run league4p --agent "$A" --fast-agent "$F" --full-prob 0.25 --fast-record 1 --games 40 --chunk 10 --seed 77 --league "$L" --league-prob 0.5
run p3base --agent "$A" --fast-agent "$F" --full-prob 0.3 --fast-record 0.5 --games 20 --chunk 10 --seed 78 --players 3 --fake-base
run p2 --agent "$A" --games 10 --chunk 5 --seed 79 --players 2 --temp-moves 5
run seats3 --agent "$A" --games 10 --chunk 10 --seed 80 --league "$L" --league-prob 1 --league-seats 3
run beer4p --agent "$A" --fast-agent "$F" --full-prob 0.25 --fast-record 1 --games 20 --chunk 10 --seed 81 --league "$L" --league-prob 0.3 --fake-beer
for lv in "" "--fake-beer"; do
	C='az:w=x,sims=40,c=0.5'
	O='az:w=y,sims=20,c=0.5;az:w=z,sims=30,score=0.3'
	(cd engine && node tools/rs-arena-ref.ts --candidate "$C" --opponents "$O" --games 25 --seed 9 $lv) > "$OUT/ts-arena.txt"
	rm -rf "$OUT/rs-arena"
	engine-rs/target/release/arena --candidate "$C" --opponents "$O" --games 25 --chunk 25 --seed 9 --threads 1 --fake $lv --out "$W/rs-arena" >/dev/null 2>&1
	node -e "const fs=require('fs');const ts=fs.readFileSync(process.argv[1],'utf8').trim().split('\n').map(JSON.parse);const rs=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));const k=['seed','seat','shares','vp','steps','decisions'];const bad=ts.filter((a,i)=>!rs[i]||k.some(x=>JSON.stringify(a[x])!==JSON.stringify(rs[i][x])));console.log('arena '+(process.argv[3]||'ext')+': '+ts.length+' games '+(bad.length||ts.length!==rs.length?'DIFFERENT':'IDENTICAL'))" "$OUT/ts-arena.txt" "$OUT/rs-arena/chunk-0000.json" "$lv"
done
