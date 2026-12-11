// sfc32: small, fast, and its whole state is four uint32s, so it lives inside the
// JSON game state and a cloned state continues the same stream.

export type RngState = [number, number, number, number];

export function seedRng(seed: number): RngState {
	const s: RngState = [0x9e3779b9, 0x243f6a88, 0xb7e15162, seed >>> 0];
	for (let i = 0; i < 15; i++) {
		nextU32(s);
	}
	return s;
}

export function nextU32(s: RngState): number {
	let [a, b, c, d] = s;
	const r = (((a + b) | 0) + d) | 0;
	d = (d + 1) | 0;
	a = b ^ (b >>> 9);
	b = (c + (c << 3)) | 0;
	c = (c << 21) | (c >>> 11);
	c = (c + r) | 0;
	s[0] = a;
	s[1] = b;
	s[2] = c;
	s[3] = d;
	return r >>> 0;
}

export function randInt(s: RngState, n: number): number {
	return Math.floor((nextU32(s) / 4294967296) * n);
}

export function shuffleInPlace<T>(arr: T[], s: RngState): void {
	for (let i = arr.length - 1; i > 0; i--) {
		const j = randInt(s, i + 1);
		const tmp = arr[i] as T;
		arr[i] = arr[j] as T;
		arr[j] = tmp;
	}
}
