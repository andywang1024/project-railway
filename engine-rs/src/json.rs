// A minimal JSON reader (chunk stats files written by this crate or by selfplay.ts).

#[derive(Debug, Clone)]
pub enum Json {
	Null,
	Bool(bool),
	Num(f64),
	Str(String),
	Arr(Vec<Json>),
	Obj(Vec<(String, Json)>),
}

impl Json {
	pub fn get(&self, key: &str) -> Option<&Json> {
		match self {
			Json::Obj(kv) => kv.iter().find(|(k, _)| k == key).map(|(_, v)| v),
			_ => None,
		}
	}
	pub fn num(&self) -> Option<f64> {
		match self {
			Json::Num(x) => Some(*x),
			_ => None,
		}
	}
	pub fn arr(&self) -> &[Json] {
		match self {
			Json::Arr(v) => v,
			_ => &[],
		}
	}
	pub fn entries(&self) -> &[(String, Json)] {
		match self {
			Json::Obj(v) => v,
			_ => &[],
		}
	}
	pub fn str(&self) -> Option<&str> {
		match self {
			Json::Str(s) => Some(s),
			_ => None,
		}
	}
}

pub fn parse(text: &str) -> Result<Json, String> {
	let b = text.as_bytes();
	let mut i = 0;
	let v = value(b, &mut i)?;
	ws(b, &mut i);
	if i != b.len() {
		return Err(format!("trailing data at {i}"));
	}
	Ok(v)
}

fn ws(b: &[u8], i: &mut usize) {
	while *i < b.len() && (b[*i] as char).is_ascii_whitespace() {
		*i += 1;
	}
}

fn value(b: &[u8], i: &mut usize) -> Result<Json, String> {
	ws(b, i);
	if *i >= b.len() {
		return Err("unexpected end".into());
	}
	match b[*i] {
		b'{' => {
			*i += 1;
			let mut kv = Vec::new();
			ws(b, i);
			if b[*i] == b'}' {
				*i += 1;
				return Ok(Json::Obj(kv));
			}
			loop {
				ws(b, i);
				let k = match value(b, i)? {
					Json::Str(s) => s,
					_ => return Err("object key".into()),
				};
				ws(b, i);
				if b[*i] != b':' {
					return Err("expected :".into());
				}
				*i += 1;
				let v = value(b, i)?;
				kv.push((k, v));
				ws(b, i);
				match b[*i] {
					b',' => *i += 1,
					b'}' => {
						*i += 1;
						return Ok(Json::Obj(kv));
					}
					_ => return Err("expected , or }".into()),
				}
			}
		}
		b'[' => {
			*i += 1;
			let mut v = Vec::new();
			ws(b, i);
			if b[*i] == b']' {
				*i += 1;
				return Ok(Json::Arr(v));
			}
			loop {
				v.push(value(b, i)?);
				ws(b, i);
				match b[*i] {
					b',' => *i += 1,
					b']' => {
						*i += 1;
						return Ok(Json::Arr(v));
					}
					_ => return Err("expected , or ]".into()),
				}
			}
		}
		b'"' => {
			*i += 1;
			let mut s = String::new();
			while b[*i] != b'"' {
				if b[*i] == b'\\' {
					*i += 1;
					match b[*i] {
						b'n' => s.push('\n'),
						b't' => s.push('\t'),
						b'u' => {
							let h = std::str::from_utf8(&b[*i + 1..*i + 5]).map_err(|e| e.to_string())?;
							let c = u32::from_str_radix(h, 16).map_err(|e| e.to_string())?;
							s.push(char::from_u32(c).unwrap_or('?'));
							*i += 4;
						}
						c => s.push(c as char),
					}
					*i += 1;
				} else {
					let start = *i;
					while b[*i] != b'"' && b[*i] != b'\\' {
						*i += 1;
					}
					s.push_str(std::str::from_utf8(&b[start..*i]).map_err(|e| e.to_string())?);
				}
			}
			*i += 1;
			Ok(Json::Str(s))
		}
		b't' => {
			*i += 4;
			Ok(Json::Bool(true))
		}
		b'f' => {
			*i += 5;
			Ok(Json::Bool(false))
		}
		b'n' => {
			*i += 4;
			Ok(Json::Null)
		}
		_ => {
			let start = *i;
			while *i < b.len() && matches!(b[*i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
				*i += 1;
			}
			std::str::from_utf8(&b[start..*i]).unwrap().parse().map(Json::Num).map_err(|e| format!("number: {e}"))
		}
	}
}
