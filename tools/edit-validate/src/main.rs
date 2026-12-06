//! Reads JSONL `{"id": ..., "input": "...", "cwd": "..."?}` on stdin and writes
//! `{"id": ..., "ok": bool, "error": "..."?}` per line, using omp's own hashline
//! split + section parser (the same checks `HashlineEngine::stage` runs before
//! touching files). File-tag staleness cannot be judged offline and is not checked.
use std::io::{BufRead, Write};
use std::path::Path;

use omp_edit::modes::hashline::input::{Patch, SplitOptions};
use serde_json::{Value, json};

fn validate(input: &str, cwd: Option<&str>) -> Result<(), String> {
	if input.is_empty() {
		return Err("empty input".into());
	}
	let options = SplitOptions { cwd: cwd.map(Path::new), path: None };
	let patch = Patch::parse(input, &options).map_err(|e| e.to_string())?;
	if patch.sections.is_empty() {
		return Err("No hashline sections found in input.".into());
	}
	for section in &patch.sections {
		section.parse().map_err(|e| format!("{}: {e}", section.path))?;
	}
	Ok(())
}

fn main() {
	let stdin = std::io::stdin().lock();
	let mut out = std::io::stdout().lock();
	for line in stdin.lines() {
		let line = line.expect("stdin");
		if line.trim().is_empty() {
			continue;
		}
		let req: Value = serde_json::from_str(&line).expect("request json");
		let input = req.get("input").and_then(Value::as_str).unwrap_or_default();
		let cwd = req.get("cwd").and_then(Value::as_str);
		let result = std::panic::catch_unwind(|| validate(input, cwd))
			.unwrap_or_else(|_| Err("parser panic".into()));
		let resp = match result {
			Ok(()) => json!({"id": req["id"], "ok": true}),
			Err(error) => json!({"id": req["id"], "ok": false, "error": error}),
		};
		serde_json::to_writer(&mut out, &resp).expect("stdout");
		// One response per request line, flushed, so callers can drive it as a coprocess.
		out.write_all(b"\n").and_then(|()| out.flush()).expect("stdout");
	}
}
