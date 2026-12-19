"""Zero-dependency local web UI for Grounded Answer Checker."""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from checker.verifier import check_answer

EXAMPLES_PATH = Path(__file__).parent / "examples" / "test_cases.json"

INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Grounded Answer Checker</title>
  <style>
    :root {
      --bg: #f6f8fa;
      --surface: #ffffff;
      --border: #d0d7de;
      --text: #1f2328;
      --muted: #59636e;
      --accent: #0969da;
      --accent-hover: #0550ae;
      --supported-bg: #dafbe1;
      --supported-fg: #116329;
      --supported-bd: #82e596;
      --unsupported-bg: #ffebe9;
      --unsupported-fg: #82071e;
      --unsupported-bd: #ff818266;
      --partial-bg: #fff8c5;
      --partial-fg: #6f4e00;
      --partial-bd: #d4a72c66;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }

    .container {
      max-width: 960px;
      margin: 0 auto;
      padding: 28px 20px 48px;
    }

    header h1 {
      margin: 0 0 6px;
      font-size: 1.75rem;
      letter-spacing: -0.02em;
    }

    header p {
      margin: 0 0 20px;
      color: var(--muted);
      font-size: 0.96rem;
    }

    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 20px;
      box-shadow: 0 1px 2px rgba(31, 35, 40, 0.04);
    }

    .examples-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      margin-bottom: 16px;
    }

    .examples-bar span {
      font-size: 0.85rem;
      font-weight: 600;
      color: var(--muted);
      margin-right: 4px;
    }

    .grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
    }

    @media (max-width: 720px) {
      .grid { grid-template-columns: 1fr; }
    }

    label {
      display: block;
      font-weight: 600;
      font-size: 0.9rem;
      margin-bottom: 6px;
    }

    textarea {
      width: 100%;
      min-height: 150px;
      resize: vertical;
      padding: 10px 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      font: inherit;
      font-size: 0.94rem;
      color: var(--text);
      background: #fff;
    }

    textarea:focus {
      outline: none;
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(9, 105, 218, 0.15);
    }

    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 16px;
      align-items: center;
    }

    button {
      cursor: pointer;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #fff;
      color: var(--text);
      padding: 8px 14px;
      font: inherit;
      font-size: 0.9rem;
      font-weight: 600;
      transition: background 0.12s ease, border-color 0.12s ease;
    }

    button:hover { background: #f3f4f6; }

    button.primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
      padding: 9px 18px;
    }

    button.primary:hover {
      background: var(--accent-hover);
      border-color: var(--accent-hover);
    }

    button.example-btn {
      font-size: 0.82rem;
      padding: 5px 10px;
      font-weight: 500;
    }

    .results {
      margin-top: 22px;
      display: none;
    }

    .results.visible { display: block; }

    .overall {
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 14px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }

    .overall h2 {
      margin: 0;
      font-size: 1.15rem;
    }

    .badge {
      display: inline-block;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 700;
      letter-spacing: 0.02em;
      border: 1px solid transparent;
    }

    .badge.SUPPORTED {
      background: var(--supported-bg);
      color: var(--supported-fg);
      border-color: var(--supported-bd);
    }

    .badge.NOT_SUPPORTED {
      background: var(--unsupported-bg);
      color: var(--unsupported-fg);
      border-color: var(--unsupported-bd);
    }

    .badge.PARTIALLY_SUPPORTED {
      background: var(--partial-bg);
      color: var(--partial-fg);
      border-color: var(--partial-bd);
    }

    .claim-card {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px 16px;
      margin-bottom: 10px;
      background: #fafbfc;
    }

    .claim-header {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 6px;
    }

    .claim-title {
      font-weight: 600;
      font-size: 0.96rem;
    }

    .claim-explanation {
      margin: 0;
      font-size: 0.88rem;
      color: var(--muted);
    }

    .error-msg {
      margin-top: 12px;
      color: var(--unsupported-fg);
      font-size: 0.9rem;
      display: none;
    }

    .error-msg.visible { display: block; }

    footer {
      margin-top: 20px;
      font-size: 0.82rem;
      color: var(--muted);
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Grounded Answer Checker</h1>
      <p>Paste a reference policy document and an AI-generated answer to check every claim deterministically (no external AI APIs).</p>
    </header>

    <section class="card">
      <div class="examples-bar">
        <span>Load example:</span>
        <div id="example-buttons"></div>
      </div>

      <div class="grid">
        <div>
          <label for="reference">Reference Policy Document</label>
          <textarea id="reference" placeholder="Paste the source policy document here..."></textarea>
        </div>
        <div>
          <label for="answer">AI-Generated Answer</label>
          <textarea id="answer" placeholder="Paste the AI-generated answer here..."></textarea>
        </div>
      </div>

      <div class="actions">
        <button id="check-btn" class="primary" type="button">Check Answer</button>
        <button id="clear-btn" type="button">Clear</button>
      </div>

      <div id="error-msg" class="error-msg"></div>
    </section>

    <section id="results" class="card results" aria-live="polite">
      <div class="overall">
        <h2>Verification Results</h2>
        <span id="overall-badge" class="badge"></span>
      </div>
      <div id="claims-list"></div>
    </section>

    <footer>
      Note: Uses deterministic text matching, token coverage, and rule-based numeric/negation/timing checks. It does not perform deep semantic or paraphrase understanding.
    </footer>
  </div>

  <script>
    const refInput = document.getElementById("reference");
    const ansInput = document.getElementById("answer");
    const checkBtn = document.getElementById("check-btn");
    const clearBtn = document.getElementById("clear-btn");
    const exampleButtons = document.getElementById("example-buttons");
    const resultsSection = document.getElementById("results");
    const overallBadge = document.getElementById("overall-badge");
    const claimsList = document.getElementById("claims-list");
    const errorMsg = document.getElementById("error-msg");

    function showError(message) {
      errorMsg.textContent = message;
      errorMsg.classList.add("visible");
    }

    function clearError() {
      errorMsg.textContent = "";
      errorMsg.classList.remove("visible");
    }

    function formatExampleName(name) {
      return name.replace(/_/g, " ").replace(/\\b\\w/g, (c) => c.toUpperCase());
    }

    function renderResults(report) {
      overallBadge.textContent = report.overall_verdict;
      overallBadge.className = "badge " + report.overall_verdict;

      claimsList.innerHTML = "";
      if (!report.claims || report.claims.length === 0) {
        const empty = document.createElement("p");
        empty.className = "claim-explanation";
        empty.textContent = "No claims were found in the answer.";
        claimsList.appendChild(empty);
      } else {
        report.claims.forEach((item, index) => {
          const card = document.createElement("div");
          card.className = "claim-card";

          const header = document.createElement("div");
          header.className = "claim-header";

          const title = document.createElement("div");
          title.className = "claim-title";
          title.textContent = `Claim ${index + 1}: ${item.claim}`;

          const badge = document.createElement("span");
          badge.className = "badge " + item.verdict;
          badge.textContent = item.verdict;

          const explanation = document.createElement("p");
          explanation.className = "claim-explanation";
          explanation.textContent = item.explanation;

          header.appendChild(title);
          header.appendChild(badge);
          card.appendChild(header);
          card.appendChild(explanation);
          claimsList.appendChild(card);
        });
      }

      resultsSection.classList.add("visible");
    }

    async function loadExamples() {
      try {
        const res = await fetch("/api/examples");
        if (!res.ok) return;
        const examples = await res.json();
        examples.forEach((ex) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "example-btn";
          btn.textContent = formatExampleName(ex.name);
          btn.addEventListener("click", () => {
            refInput.value = ex.reference;
            ansInput.value = ex.answer;
            clearError();
            verifyNow();
          });
          exampleButtons.appendChild(btn);
        });
      } catch (_) {
        // Examples bar is optional.
      }
    }

    async function verifyNow() {
      clearError();
      const reference = refInput.value.trim();
      const answer = ansInput.value.trim();

      if (!reference || !answer) {
        resultsSection.classList.remove("visible");
        showError("Please enter both a reference policy document and an AI-generated answer.");
        return;
      }

      checkBtn.disabled = true;
      checkBtn.textContent = "Checking...";
      try {
        const res = await fetch("/api/verify", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ reference, answer }),
        });
        const data = await res.json();
        if (!res.ok) {
          showError(data.error || "Verification failed.");
          return;
        }
        renderResults(data);
      } catch (err) {
        showError("Could not reach the local server. Make sure web.py is running.");
      } finally {
        checkBtn.disabled = false;
        checkBtn.textContent = "Check Answer";
      }
    }

    checkBtn.addEventListener("click", verifyNow);
    clearBtn.addEventListener("click", () => {
      refInput.value = "";
      ansInput.value = "";
      clearError();
      resultsSection.classList.remove("visible");
    });

    loadExamples();
  </script>
</body>
</html>
"""


def _load_examples() -> list[dict[str, Any]]:
    if not EXAMPLES_PATH.exists():
        return []
    return json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))


class CheckerRequestHandler(BaseHTTPRequestHandler):
    """Serve the web UI and JSON verification endpoints."""

    def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/" or self.path.startswith("/?"):
            self._send_html(INDEX_HTML)
        elif self.path == "/api/examples":
            self._send_json(_load_examples())
        else:
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/verify":
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json({"error": "Invalid JSON body."}, status=HTTPStatus.BAD_REQUEST)
            return

        reference = payload.get("reference")
        answer = payload.get("answer")
        if not isinstance(reference, str) or not isinstance(answer, str):
            self._send_json(
                {"error": "Both 'reference' and 'answer' must be strings."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        report = check_answer(reference, answer)
        self._send_json(report)

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console output concise.
        print(f"[web] {self.address_string()} - {format % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local Grounded Answer Checker web UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind.")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on.")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), CheckerRequestHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Grounded Answer Checker UI running at {url}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
