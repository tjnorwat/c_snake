#!/usr/bin/env python3
"""Minimal stdlib HTTP collector for distributed selfplay TRV2 shards & endgame seeds."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from seed_utils import RECORD_V2_SIZE, SEED_SIZE, validate_seed_bytes, validate_trv2_bytes

MAX_UPLOAD_GZ_BYTES = 64 * 1024 * 1024
MAX_DECOMPRESSED_BYTES = 256 * 1024 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def safe_name(s: str, max_len: int = 40) -> str:
    out = "".join(c if (c.isalnum() or c in "-_") else "_" for c in s)[:max_len]
    return out or "anon"


def safe_gunzip(gz_bytes: bytes, limit: int = MAX_DECOMPRESSED_BYTES) -> tuple[bool, str, bytes]:
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(gz_bytes)) as gz:
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = gz.read(1 << 20)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    return False, f"decompressed payload exceeds {limit} bytes", b""
                chunks.append(chunk)
            return True, "ok", b"".join(chunks)
    except Exception as exc:
        return False, f"gzip error: {exc}", b""


class CollectorState:
    def __init__(self, args: argparse.Namespace) -> None:
        self.lock = threading.Lock()
        self.data_dir: Path = args.data_dir
        self.eval_path: Path = args.nnue
        if not self.eval_path.is_file():
            raise SystemExit(f"--nnue file not found: {self.eval_path}")
        self.eval_bytes: bytes = self.eval_path.read_bytes()
        self.eval_sha256 = hashlib.sha256(self.eval_bytes).hexdigest()
        # Optional opponent pool for true cross-play inside the same wave.
        self.pool_by_sha: dict[str, tuple[Path, bytes]] = {
            self.eval_sha256: (self.eval_path, self.eval_bytes)
        }
        self.pool_entries: list[tuple[str, str, int]] = []  # (name, sha256, weight)
        for raw_spec in args.nnue_pool or []:
            if ":" in raw_spec:
                p_str, w_str = raw_spec.rsplit(":", 1)
                wt = int(w_str)
            else:
                p_str, wt = raw_spec, 1
            if wt < 1:
                raise SystemExit(f"--nnue-pool weight must be >= 1: {raw_spec}")
            p = Path(p_str)
            if not p.is_file():
                raise SystemExit(f"--nnue-pool file not found: {p}")
            b = p.read_bytes()
            sha = hashlib.sha256(b).hexdigest()
            self.pool_by_sha[sha] = (p, b)
            self.pool_entries.append((p.name, sha, wt))
        if self.pool_entries:
            wg = math.gcd(*(w for _, _, w in self.pool_entries))
            self.pool_entries = [(n, s, w // wg) for n, s, w in self.pool_entries]
        self.pool_weight_total = sum(w for _, _, w in self.pool_entries)
        self.seed_pack: Path | None = args.seed_pack if (args.seed_pack and args.seed_pack.is_file()) else None
        if args.seed_pack is not None and self.seed_pack is None:
            raise SystemExit(f"--seed-pack file not found: {args.seed_pack}")
        self.seed_pack_bytes: bytes | None = self.seed_pack.read_bytes() if self.seed_pack else None
        self.seed_pack_sha256 = (
            hashlib.sha256(self.seed_pack_bytes).hexdigest() if self.seed_pack_bytes is not None else ""
        )
        self.seed_pack_pct = args.seed_pack_pct if self.seed_pack is not None else 0
        if self.seed_pack_pct < 0 or self.seed_pack_pct > 100:
            raise SystemExit("--seed-pack-pct must be in [0, 100]")
        if self.pool_entries or (self.seed_pack is not None and self.seed_pack_pct != 100):
            sig_obj = {
                "primary": self.eval_sha256,
                "pool": [(sha, wt) for _, sha, wt in self.pool_entries],
                "seed_pack": self.seed_pack_sha256,
                "seed_pack_pct": self.seed_pack_pct,
            }
            self.wave_sig_sha256 = hashlib.sha256(
                json.dumps(sig_obj, sort_keys=True).encode("utf-8")
            ).hexdigest()
        else:
            self.wave_sig_sha256 = self.eval_sha256
        self.job_games = args.job_games
        self.depth = args.depth
        self.depth_hi = args.depth_hi
        self.depth_hi_len = args.depth_hi_len
        self.node_limit = args.nodes
        self.max_turns = args.max_turns
        self.open_noise_turns = args.open_noise_turns
        self.open_eps = args.open_eps
        self.mid_eps = args.mid_eps
        self.food_boost_chance = args.food_boost_chance
        self.food_boost_min = args.food_boost_min
        self.food_boost_until_len = args.food_boost_until_len
        self.record_min_len = args.record_min_len
        self.max_jobs = max(0, args.max_jobs)
        self.tokens: dict[str, str] = {}
        if args.tokens is not None:
            if not args.tokens.is_file():
                raise SystemExit(f"--tokens file not found: {args.tokens}")
            raw = json.loads(args.tokens.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or not raw:
                raise SystemExit(f"--tokens file must be a non-empty JSON object: {args.tokens}")
            for k, v in raw.items():
                ks = str(k)
                if not ks:
                    raise SystemExit(f"--tokens file contains an empty token key: {args.tokens}")
                self.tokens[ks] = safe_name(str(v))

        self.quarantine_dir = self.data_dir / "quarantine"
        self.quarantine_seeds_dir = self.data_dir / "quarantine_seeds"
        self.approved_dir = self.data_dir / "approved"
        self.state_file = self.data_dir / "state.json"
        self.approved_stats_file = self.data_dir / "approved_stats.json"
        for d in (self.quarantine_dir, self.quarantine_seeds_dir, self.approved_dir):
            d.mkdir(parents=True, exist_ok=True)

        if self.state_file.is_file():
            st = json.loads(self.state_file.read_text(encoding="utf-8"))
            self.next_seed = int(st.get("next_seed", args.seed_start))
            self.next_game_offset = int(st.get("next_game_offset", 0))
            self.next_seed_offset = int(st.get("next_seed_offset", 0))
            self.quarantined_shards = int(st.get("quarantined_shards", 0))
            self.wave_eval_sha256 = str(st.get("wave_eval_sha256", ""))
            self.wave_jobs_assigned = int(st.get("wave_jobs_assigned", 0))
            self.wave_jobs_completed = int(st.get("wave_jobs_completed", self.wave_jobs_assigned))
            if args.reset_jobs or self.wave_eval_sha256 != self.wave_sig_sha256:
                self.wave_eval_sha256 = self.wave_sig_sha256
                self.wave_jobs_assigned = 0
                self.wave_jobs_completed = 0
                self._save_locked()
        else:
            self.next_seed = args.seed_start
            self.next_game_offset = 0
            self.next_seed_offset = 0
            self.quarantined_shards = 0
            self.wave_eval_sha256 = self.wave_sig_sha256
            self.wave_jobs_assigned = 0
            self.wave_jobs_completed = 0
            self._save_locked()

    def _read_approved_positions(self) -> int:
        if not self.approved_stats_file.is_file():
            return 0
        try:
            st = json.loads(self.approved_stats_file.read_text(encoding="utf-8"))
            return int(st.get("approved_positions", 0))
        except Exception:
            return 0

    def _save_locked(self) -> None:
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "next_seed": self.next_seed,
                    "next_game_offset": self.next_game_offset,
                    "next_seed_offset": self.next_seed_offset,
                    "quarantined_shards": self.quarantined_shards,
                    "wave_eval_sha256": self.wave_eval_sha256,
                    "wave_jobs_assigned": self.wave_jobs_assigned,
                    "wave_jobs_completed": self.wave_jobs_completed,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        tmp.replace(self.state_file)

    def _pick_opp(self, job_idx: int) -> tuple[str, str]:
        if not self.pool_entries:
            return "", ""
        # Deterministic exact weighted schedule across GCD-reduced weights.
        pos = job_idx % self.pool_weight_total
        acc = 0
        for name, sha, wt in self.pool_entries:
            acc += wt
            if pos < acc:
                if sha == self.eval_sha256:
                    return "", ""
                return name, sha
        return "", ""

    def _job_uses_seed_pack(self, job_idx: int) -> bool:
        if self.seed_pack is None or self.seed_pack_pct <= 0:
            return False
        if self.seed_pack_pct >= 100:
            return True
        return ((job_idx + 1) * self.seed_pack_pct) // 100 != (job_idx * self.seed_pack_pct) // 100

    def validate_job_meta(self, job_meta: object) -> tuple[bool, str]:
        if not isinstance(job_meta, dict):
            return False, "X-Job-Meta must be a JSON object"
        expected_exact = {
            "depth": self.depth,
            "depth_hi": self.depth_hi,
            "depth_hi_len": self.depth_hi_len,
            "nodes": self.node_limit,
            "max_turns": self.max_turns,
            "open_noise_turns": self.open_noise_turns,
            "open_eps": self.open_eps,
            "mid_eps": self.mid_eps,
            "food_boost_chance": self.food_boost_chance,
            "food_boost_min": self.food_boost_min,
            "food_boost_until_len": self.food_boost_until_len,
            "record_min_len": self.record_min_len,
        }
        for key, want in expected_exact.items():
            if key not in job_meta or job_meta[key] != want:
                return False, f"X-Job-Meta mismatch for {key}: got {job_meta.get(key)!r}, expected {want!r}"
        has_sp = job_meta.get("has_seed_pack")
        sp_sha = job_meta.get("seed_pack_sha256")
        if not isinstance(has_sp, bool):
            return False, "X-Job-Meta missing boolean has_seed_pack"
        if has_sp:
            if self.seed_pack is None or self.seed_pack_pct <= 0:
                return False, "X-Job-Meta unexpectedly has_seed_pack=True"
            if sp_sha != self.seed_pack_sha256:
                return False, f"X-Job-Meta seed_pack_sha256 mismatch: got {sp_sha!r}"
        else:
            if self.seed_pack is not None and self.seed_pack_pct >= 100:
                return False, "X-Job-Meta missing required seed pack"
            if sp_sha not in ("", None):
                return False, f"X-Job-Meta unexpected seed_pack_sha256 when has_seed_pack=False: {sp_sha!r}"
        eval_b_sha = job_meta.get("eval_b_sha256", "")
        if not isinstance(eval_b_sha, str) or (eval_b_sha and eval_b_sha not in self.pool_by_sha):
            return False, f"X-Job-Meta eval_b_sha256 not in configured pool: {eval_b_sha!r}"
        seed = job_meta.get("seed")
        games = job_meta.get("games")
        seed_offset = job_meta.get("seed_offset", 0)
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            return False, "X-Job-Meta missing valid non-negative integer seed"
        if not isinstance(games, int) or isinstance(games, bool) or games < 1:
            return False, "X-Job-Meta missing valid positive integer games"
        if not isinstance(seed_offset, int) or isinstance(seed_offset, bool) or seed_offset < 0:
            return False, "X-Job-Meta invalid seed_offset"
        return True, "ok"

    def resolve_contributor(self, token: str) -> str | None:
        if not self.tokens:
            # Open-quarantine mode if no token allowlist was configured.
            return "tok_" + hashlib.sha256((token or "anon").encode()).hexdigest()[:10]
        for k, name in self.tokens.items():
            if secrets.compare_digest(token, k):
                return name
        return None

    def job_spec(self, assign: bool) -> dict | None:
        with self.lock:
            if assign and self.max_jobs > 0 and self.wave_jobs_completed >= self.max_jobs:
                return None
            job_idx = self.wave_jobs_assigned
            seed = self.next_seed
            game_offset = self.next_game_offset
            opp_name, opp_sha = self._pick_opp(job_idx)
            use_sp = self._job_uses_seed_pack(job_idx)
            seed_offset = self.next_seed_offset if use_sp else 0
            if assign:
                self.next_seed += 100000003
                self.next_game_offset += self.job_games
                if use_sp:
                    self.next_seed_offset += self.job_games
                self.wave_jobs_assigned += 1
                self._save_locked()
            remaining = max(0, self.max_jobs - self.wave_jobs_completed) if self.max_jobs > 0 else None
            return {
                "eval_name": self.eval_path.name,
                "eval_sha256": self.eval_sha256,
                "eval_b_name": opp_name,
                "eval_b_sha256": opp_sha,
                "format": "v2",
                "games": self.job_games,
                "seed": seed,
                "game_offset": game_offset,
                "seed_offset": seed_offset,
                "depth": self.depth,
                "depth_hi": self.depth_hi,
                "depth_hi_len": self.depth_hi_len,
                "nodes": self.node_limit,
                "max_turns": self.max_turns,
                "open_noise_turns": self.open_noise_turns,
                "open_eps": self.open_eps,
                "mid_eps": self.mid_eps,
                "food_boost_chance": self.food_boost_chance,
                "food_boost_min": self.food_boost_min,
                "food_boost_until_len": self.food_boost_until_len,
                "record_min_len": self.record_min_len,
                "has_seed_pack": use_sp,
                "seed_pack_sha256": self.seed_pack_sha256 if use_sp else "",
                "pool": [{"name": n, "sha256": s[:12], "weight": w} for n, s, w in self.pool_entries],
                "seed_pack_pct": self.seed_pack_pct,
                "max_jobs": self.max_jobs,
                "jobs_assigned": self.wave_jobs_assigned,
                "jobs_completed": self.wave_jobs_completed,
                "jobs_remaining": remaining,
                "quarantined_shards": self.quarantined_shards,
                "approved_positions": self._read_approved_positions(),
            }


def make_handler(state: CollectorState):
    class Handler(BaseHTTPRequestHandler):
        timeout = 60

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args) -> None:
            ip = self.headers.get("X-Forwarded-For", "").split(",")[0].strip() or self.client_address[0]
            print(f"[collector] {ip} {fmt % args}", flush=True)

        def do_GET(self) -> None:
            if self.path == "/status":
                self._send_json(200, state.job_spec(assign=False))
                return
            if self.path == "/job":
                token = self.headers.get("X-Contributor-Token", "")
                if state.resolve_contributor(token) is None:
                    self._send_json(403, {"error": "invalid contributor token"})
                    return
                spec = state.job_spec(assign=True)
                if spec is None:
                    with state.lock:
                        assigned = state.wave_jobs_assigned
                        completed = state.wave_jobs_completed
                    self._send_json(
                        410,
                        {
                            "error": "max jobs reached",
                            "max_jobs": state.max_jobs,
                            "jobs_assigned": assigned,
                            "jobs_completed": completed,
                        },
                    )
                    return
                self._send_json(200, spec)
                return
            if self.path == "/eval" or self.path.startswith("/eval/"):
                token = self.headers.get("X-Contributor-Token", "")
                if state.resolve_contributor(token) is None:
                    self._send_json(403, {"error": "invalid contributor token"})
                    return
                if self.path == "/eval":
                    epath, data, esha = state.eval_path, state.eval_bytes, state.eval_sha256
                else:
                    req_sha = self.path[len("/eval/") :]
                    entry = state.pool_by_sha.get(req_sha)
                    if entry is None:
                        self._send_json(404, {"error": f"eval sha not found in pool: {req_sha}"})
                        return
                    epath, data = entry
                    esha = req_sha
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("X-Eval-Sha256", esha)
                self.send_header("X-Eval-Name", epath.name)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if self.path == "/seed-pack":
                token = self.headers.get("X-Contributor-Token", "")
                if state.resolve_contributor(token) is None:
                    self._send_json(403, {"error": "invalid contributor token"})
                    return
                if state.seed_pack_bytes is None:
                    self._send_json(404, {"error": "no seed pack configured"})
                    return
                data = state.seed_pack_bytes
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("X-Seed-Pack-Sha256", state.seed_pack_sha256)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path not in ("/upload", "/upload-seeds"):
                self._send_json(404, {"error": "not found"})
                return
            token = self.headers.get("X-Contributor-Token", "")
            contributor = state.resolve_contributor(token)
            if contributor is None:
                self._send_json(403, {"error": "invalid contributor token"})
                return

            try:
                clen = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "bad Content-Length"})
                return
            if clen <= 0 or clen > MAX_UPLOAD_GZ_BYTES:
                self._send_json(413, {"error": f"upload size must be in (0, {MAX_UPLOAD_GZ_BYTES}]"})
                return
            body = self.rfile.read(clen)
            if len(body) != clen:
                self._send_json(400, {"error": "truncated upload"})
                return

            if self.path == "/upload":
                eval_sha = self.headers.get("X-Eval-Sha256", "")
                if eval_sha != state.eval_sha256:
                    self._send_json(409, {"error": "eval SHA256 mismatch", "expected": state.eval_sha256})
                    return
                enc = self.headers.get("Content-Encoding", "").lower()
                if enc == "gzip":
                    ok_gz, msg_gz, raw = safe_gunzip(body)
                    if not ok_gz:
                        self._send_json(400, {"error": msg_gz})
                        return
                else:
                    raw = body
                want_sha = self.headers.get("X-Shard-Sha256", "")
                got_sha = hashlib.sha256(raw).hexdigest()
                if want_sha and not secrets.compare_digest(want_sha, got_sha):
                    self._send_json(400, {"error": "shard SHA256 mismatch"})
                    return
                ok, msg, recs = validate_trv2_bytes(raw)
                if not ok or recs is None:
                    self._send_json(422, {"error": f"TRV2 validation failed: {msg}"})
                    return
                meta_hdr = self.headers.get("X-Job-Meta", "{}")
                try:
                    job_meta = json.loads(meta_hdr)
                except json.JSONDecodeError:
                    self._send_json(400, {"error": "invalid X-Job-Meta JSON"})
                    return
                ok_meta, msg_meta = state.validate_job_meta(job_meta)
                if not ok_meta:
                    self._send_json(422, {"error": msg_meta})
                    return

                out_dir = state.quarantine_dir / contributor
                out_dir.mkdir(parents=True, exist_ok=True)
                shard_id = f"{int(time.time())}_{got_sha[:12]}"
                bin_path = out_dir / f"{shard_id}.bin"
                meta_path = out_dir / f"{shard_id}.meta.json"
                bin_tmp = out_dir / f".{shard_id}.bin.tmp"
                meta_tmp = out_dir / f".{shard_id}.meta.json.tmp"
                bin_tmp.write_bytes(raw)
                bin_tmp.replace(bin_path)
                meta = {
                    "shard_id": shard_id,
                    "contributor": contributor,
                    "ts": int(time.time()),
                    "eval_sha256": eval_sha,
                    "shard_sha256": got_sha,
                    "bytes": len(raw),
                    "positions": len(raw) // RECORD_V2_SIZE,
                    "job": job_meta,
                }
                meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                meta_tmp.replace(meta_path)
                with state.lock:
                    state.quarantined_shards += 1
                    state.wave_jobs_completed += 1
                    jobs_completed = state.wave_jobs_completed
                    state._save_locked()
                self._send_json(
                    201,
                    {
                        "status": "quarantined",
                        "shard_id": shard_id,
                        "positions": meta["positions"],
                        "jobs_completed": jobs_completed,
                    },
                )
                return

            # /upload-seeds
            enc = self.headers.get("Content-Encoding", "").lower()
            if enc == "gzip":
                ok_gz, msg_gz, raw = safe_gunzip(body)
                if not ok_gz:
                    self._send_json(400, {"error": msg_gz})
                    return
            else:
                raw = body
            ok, msg, seeds = validate_seed_bytes(raw)
            if not ok or seeds is None:
                self._send_json(422, {"error": f"seed validation failed: {msg}"})
                return
            got_sha = hashlib.sha256(raw).hexdigest()
            out_dir = state.quarantine_seeds_dir / contributor
            out_dir.mkdir(parents=True, exist_ok=True)
            seed_id = f"{int(time.time())}_{got_sha[:12]}"
            seed_tmp = out_dir / f".{seed_id}.bin.tmp"
            seed_tmp.write_bytes(raw)
            seed_tmp.replace(out_dir / f"{seed_id}.bin")
            self._send_json(201, {"status": "quarantined_seeds", "seed_id": seed_id, "seeds": len(raw) // SEED_SIZE})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Distributed self-play TRV2 collector server.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--nnue", type=Path, required=True, help="Active primary NNUE weights file (labels scores)")
    ap.add_argument("--nnue-pool", nargs="*", default=None, help="Optional opponent pool PATH[:WEIGHT] for true cross-play")
    ap.add_argument("--data-dir", type=Path, default=Path("collector_data"))
    ap.add_argument("--tokens", type=Path, default=None, help="Optional JSON map {token: contributor_name}")
    ap.add_argument("--seed-pack", type=Path, default=None, help="Optional BSLD seed pack served at /seed-pack")
    ap.add_argument("--seed-pack-pct", type=int, default=100, help="Percent of jobs using --seed-pack (0..100, default 100)")
    ap.add_argument("--job-games", type=int, default=2000)
    ap.add_argument("--max-jobs", type=int, default=0, help="Stop assigning jobs after N completed uploads for current eval (0=unlimited)")
    ap.add_argument("--reset-jobs", action="store_true", help="Reset wave job counter to 0 on startup")
    ap.add_argument("--seed-start", type=int, default=500000)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--depth-hi", type=int, default=0)
    ap.add_argument("--depth-hi-len", type=int, default=0)
    ap.add_argument("--nodes", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=800)
    ap.add_argument("--open-noise-turns", type=int, default=2)
    ap.add_argument("--open-eps", type=float, default=0.25)
    ap.add_argument("--mid-eps", type=float, default=0.0)
    ap.add_argument("--food-boost-chance", type=int, default=0)
    ap.add_argument("--food-boost-min", type=int, default=1)
    ap.add_argument("--food-boost-until-len", type=int, default=0)
    ap.add_argument("--record-min-len", type=int, default=0)
    args = ap.parse_args()

    state = CollectorState(args)
    if not state.tokens:
        print("WARNING: no --tokens file provided; running in open-quarantine mode", flush=True)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    pool_desc = ",".join(f"{n}:{w}" for n, _, w in state.pool_entries) if state.pool_entries else "self"
    print(
        f"collector listening on http://{args.host}:{args.port} "
        f"eval={state.eval_path.name} ({state.eval_sha256[:12]}...) "
        f"pool=[{pool_desc}] "
        f"dir={state.data_dir} seed_pack={'yes' if state.seed_pack else 'no'}"
        f"{f' ({state.seed_pack_pct}%)' if state.seed_pack else ''} "
        f"max_jobs={state.max_jobs if state.max_jobs > 0 else 'unlimited'} "
        f"(completed={state.wave_jobs_completed}, assigned={state.wave_jobs_assigned})",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
