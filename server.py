"""Localhost web server for the Linear Equation Trainer app."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from equations import MAX_VARS, MIN_VARS, LinearProblem, generate_problem

MAX_ATTEMPTS = 3
MAX_STORED_PROBLEMS = 2000
INDEX_PATH = APP_DIR / "index.html"


@dataclass
class ProblemSession:
    """Server-side tracking for an active linear equation or system problem."""

    problem_id: str
    problem: LinearProblem
    picture_mode: bool = False
    attempts: int = 0
    max_attempts: int = MAX_ATTEMPTS
    finished: bool = False
    wrong_guesses: list[dict[str, int]] = field(default_factory=list)

    def public_payload(self) -> dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "num_vars": self.problem.num_vars,
            "picture_mode": self.picture_mode,
            "variables": list(self.problem.variables),
            "equations": list(self.problem.equations),
            "attempts": self.attempts,
            "max_attempts": self.max_attempts,
        }


class ProblemStore:
    """Thread-safe bounded store of active equation sessions."""

    def __init__(self, capacity: int = MAX_STORED_PROBLEMS) -> None:
        self._capacity = capacity
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, ProblemSession] = OrderedDict()

    def create(self, num_vars: int = 1, picture_mode: bool = False) -> ProblemSession:
        problem = generate_problem(num_vars, picture_mode=picture_mode)
        session = ProblemSession(
            problem_id=uuid.uuid4().hex, problem=problem, picture_mode=picture_mode
        )
        with self._lock:
            self._sessions[session.problem_id] = session
            while len(self._sessions) > self._capacity:
                self._sessions.popitem(last=False)
        return session

    def get(self, problem_id: str) -> ProblemSession | None:
        with self._lock:
            return self._sessions.get(problem_id)


def _parse_int_answer(raw: Any) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        return int(text, 10)
    except ValueError:
        return None


def _parse_num_vars(raw: Any) -> int | None:
    val = _parse_int_answer(raw)
    if val is None or not (MIN_VARS <= val <= MAX_VARS):
        return None
    return val


def _format_solution_summary(solutions: dict[str, int], variables: list[str]) -> str:
    return ", ".join(f"{var} = {solutions[var]}" for var in variables)


class LinearEquationHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the web app and JSON API."""

    store: ProblemStore = ProblemStore()

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(f"[{self.address_string()}] {format % args}\n")

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html_bytes: bytes) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html_bytes)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(html_bytes)

    def _read_json_body(self, allow_empty: bool = False) -> dict[str, Any] | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return None
        if length == 0 and allow_empty:
            return {}
        if length <= 0 or length > 16_384:
            return None
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def _extract_num_vars(
        self, query_params: dict[str, list[str]], body: dict[str, Any] | None = None
    ) -> int | None:
        raw: Any = None
        if body is not None and "num_vars" in body:
            raw = body["num_vars"]
        elif "vars" in query_params and query_params["vars"]:
            raw = query_params["vars"][0]
        else:
            return 1
        return _parse_num_vars(raw)

    def _extract_picture_mode(
        self, query_params: dict[str, list[str]], body: dict[str, Any] | None = None
    ) -> bool:
        if body is not None and "picture_mode" in body:
            val = body["picture_mode"]
            if isinstance(val, bool):
                return val
            if isinstance(val, (int, str)):
                return str(val).strip().lower() in ("1", "true", "yes", "on")
        if "picture" in query_params and query_params["picture"]:
            return query_params["picture"][0].strip().lower() in ("1", "true", "yes", "on")
        return False

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            if not INDEX_PATH.is_file():
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": "Frontend index.html was not found."},
                )
                return
            self._send_html(INDEX_PATH.read_bytes())
            return

        if path == "/api/equation":
            qs = parse_qs(parsed.query)
            num_vars = self._extract_num_vars(qs)
            if num_vars is None:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": f"vars must be an integer from {MIN_VARS} to {MAX_VARS}."},
                )
                return
            picture_mode = self._extract_picture_mode(qs)
            session = self.store.create(num_vars, picture_mode=picture_mode)
            self._send_json(HTTPStatus.OK, session.public_payload())
            return

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/api/equation":
            body = self._read_json_body(allow_empty=True)
            if body is None:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Invalid JSON request body."},
                )
                return
            qs = parse_qs(parsed.query)
            num_vars = self._extract_num_vars(qs, body)
            if num_vars is None:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "error": f"num_vars must be an integer from {MIN_VARS} to {MAX_VARS}."
                    },
                )
                return
            picture_mode = self._extract_picture_mode(qs, body)
            session = self.store.create(num_vars, picture_mode=picture_mode)
            self._send_json(HTTPStatus.OK, session.public_payload())
            return

        if path == "/api/check":
            self._handle_check()
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    def _parse_guesses(
        self, body: dict[str, Any], variables: list[str]
    ) -> dict[str, int] | None:
        raw_answers = body.get("answers")
        if isinstance(raw_answers, dict):
            parsed: dict[str, int] = {}
            for var in variables:
                val = _parse_int_answer(raw_answers.get(var))
                if val is None:
                    return None
                parsed[var] = val
            return parsed

        # Support single-variable payload {"answer": "..."} as well.
        if len(variables) == 1 and "answer" in body:
            val = _parse_int_answer(body.get("answer"))
            if val is not None:
                return {variables[0]: val}
        return None

    def _handle_check(self) -> None:
        body = self._read_json_body()
        if body is None:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Invalid JSON request body."},
            )
            return

        problem_id = body.get("problem_id")
        if not isinstance(problem_id, str) or not problem_id:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Missing problem_id."},
            )
            return

        session = self.store.get(problem_id)
        if session is None:
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "Equation session expired. Please load a new problem."},
            )
            return

        prob = session.problem
        guesses = self._parse_guesses(body, prob.variables)
        if guesses is None:
            var_list = ", ".join(prob.variables)
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "error": f"Please enter a valid whole integer for each variable ({var_list})."
                },
            )
            return

        with self.store._lock:
            if session.finished:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {"error": "This problem is already finished. Load a new one."},
                )
                return

            is_correct = all(
                guesses[var] == prob.solutions[var] for var in prob.variables
            )
            if is_correct:
                session.finished = True
                next_session = ProblemSession(
                    problem_id=uuid.uuid4().hex,
                    problem=generate_problem(
                        prob.num_vars, picture_mode=session.picture_mode
                    ),
                    picture_mode=session.picture_mode,
                )
                self.store._sessions[next_session.problem_id] = next_session
                while len(self.store._sessions) > self.store._capacity:
                    self.store._sessions.popitem(last=False)

                sol_text = _format_solution_summary(prob.solutions, prob.variables)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "correct": True,
                        "num_vars": prob.num_vars,
                        "variables": list(prob.variables),
                        "equations": list(prob.equations),
                        "solutions": dict(prob.solutions),
                        "attempts": session.attempts,
                        "max_attempts": session.max_attempts,
                        "message": f"Congratulations! {sol_text} is correct.",
                        "next_problem": next_session.public_payload(),
                    },
                )
                return

            session.attempts += 1
            session.wrong_guesses.append(guesses)
            revealed = session.attempts >= session.max_attempts
            if revealed:
                session.finished = True

            payload: dict[str, Any] = {
                "correct": False,
                "attempts": session.attempts,
                "max_attempts": session.max_attempts,
                "revealed": revealed,
                "wrong_guesses": list(session.wrong_guesses),
            }

            if revealed:
                payload.update(
                    {
                        "num_vars": prob.num_vars,
                        "variables": list(prob.variables),
                        "equations": list(prob.equations),
                        "solutions": dict(prob.solutions),
                        "steps": [step.to_dict() for step in prob.steps],
                        "verification": prob.verification,
                        "message": (
                            f"You've used all {session.max_attempts} attempts. "
                            "Review the step-by-step solution below."
                        ),
                    }
                )
            else:
                remaining = session.max_attempts - session.attempts
                noun = "attempt" if remaining == 1 else "attempts"
                guess_text = _format_solution_summary(guesses, prob.variables)
                payload["message"] = (
                    f"Not quite! ({guess_text}) isn't right — {remaining} {noun} remaining."
                )

            self._send_json(HTTPStatus.OK, payload)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Linear Equation Trainer web server."
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("HOST", "127.0.0.1"),
        help="Host interface to bind (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8000")),
        help="Port to listen on (default: 8000)",
    )
    args = parser.parse_args()

    server = ReusableThreadingHTTPServer((args.host, args.port), LinearEquationHandler)
    url = f"http://localhost:{args.port}"
    print(
        f"Linear Equation Trainer running at {url} (bound to {args.host}:{args.port})"
    )
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
