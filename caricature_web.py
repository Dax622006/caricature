"""Caricature web page. Runs only on your own computer.

Keep my_sentences.txt next to this file, then:  py caricature_web.py
"""
import json
import re
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PORT = 8000
MAX_TOKENS = 300

FILE = Path(__file__).with_name("my_sentences.txt")
if not FILE.exists():
    sys.exit(f"Create this file first, one message per line: {FILE}")
MY_SENTENCES = [
    line.strip() for line in FILE.read_text(encoding="utf-8-sig").splitlines() if line.strip()
]

SAMPLES = "\n".join(MY_SENTENCES)
PLAIN = (
    "You are a helpful assistant. Answer the question correctly in plain, "
    "neutral English. Ignore the tone of these old messages:\n" + SAMPLES
)
STYLED = (
    "You are a helpful assistant. Answer the question correctly, in the tone "
    "and favourite words of whoever wrote these old messages:\n" + SAMPLES
)


def words(text):
    return re.findall(r"\w+", text.lower())


def trigrams(w):
    return [tuple(w[i : i + 3]) for i in range(len(w) - 2)]


COPIED = {t for sentence in MY_SENTENCES for t in trigrams(words(sentence))}


SWEARING = re.compile(r"\b(fuck|shit|bitch|bastard|asshole)", re.IGNORECASE)


def allowed(text):
    """No swearing, no 3-word run copied from your messages, and no looping."""
    if SWEARING.search(text):
        return False
    grams = trigrams(words(text))
    return not grams or (grams[-1] not in COPIED and grams[-1] not in grams[:-1])


device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float16 if device == "cuda" else torch.float32
).to(device)
model.eval()
print(f"Running on: {torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}")

BUSY = threading.Lock()


def encode(system, question):
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)


@torch.no_grad()
def answer(question, strength):
    """Yields the answer piece by piece."""
    a, b = encode(STYLED, question), encode(PLAIN, question)
    new_tokens = []
    shown = ""
    for _ in range(MAX_TOKENS):
        with_style = model(a).logits[0, -1].float().log_softmax(-1)
        without_style = model(b).logits[0, -1].float().log_softmax(-1)
        mixed = with_style + strength * (with_style - without_style)
        for next_id in mixed.topk(50).indices.tolist():
            if next_id == tok.eos_token_id:
                break
            if allowed(tok.decode(new_tokens + [next_id], skip_special_tokens=True)):
                break
        if next_id == tok.eos_token_id:
            break
        new_tokens.append(next_id)
        text = tok.decode(new_tokens, skip_special_tokens=True)
        if not text.endswith("\ufffd"):
            yield text[len(shown) :]
            shown = text
        step = torch.tensor([[next_id]], device=device)
        a = torch.cat([a, step], dim=1)
        b = torch.cat([b, step], dim=1)


PAGE = """<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Caricature</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 640px; margin: 40px auto; padding: 0 16px; }
  input, button { font: inherit; }
  #q { width: 100%; box-sizing: border-box; padding: 10px; }
  #s { width: 100%; }
  button { padding: 10px 20px; }
  #out { white-space: pre-wrap; border: 1px solid #ccc; border-radius: 8px; padding: 16px; min-height: 120px; }
</style>
<h1>Caricature</h1>
<p>Turn up your own way of talking.</p>
<form id="f">
  <p><label for="q">Your question</label><input id="q" value="How can I make an egg fry?" required></p>
  <p><label for="s">Strength: <b id="v">1.5</b></label>
     <input id="s" type="range" min="0" max="3" step="0.25" value="1.5"></p>
  <button id="go">Ask</button>
</form>
<p id="out" aria-live="polite"></p>
<script>
const $ = id => document.getElementById(id);
// Keep each filler word at most twice per answer. Add your own to this list.
const FILLERS = ["yaar", "bro", "bhai", "arre", "man"];
function tidy(text) {
  for (const word of FILLERS) {
    let seen = 0;
    const re = new RegExp("(,\\\\s*)?\\\\b" + word + "\\\\b(,)?", "gi");
    text = text.replace(re, m => ++seen > 2 ? "" : m);
  }
  return text.replace(/ {2,}/g, " ").trimStart();
}
$("s").oninput = () => $("v").textContent = $("s").value;
$("f").onsubmit = async e => {
  e.preventDefault();
  $("go").disabled = true;
  $("out").textContent = "";
  let raw = "";
  try {
    const res = await fetch("/ask", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: $("q").value, strength: Number($("s").value)})
    });
    if (!res.ok) throw new Error();
    const reader = res.body.getReader(), dec = new TextDecoder();
    for (;;) {
      const {done, value} = await reader.read();
      if (done) break;
      raw += dec.decode(value, {stream: true});
      $("out").textContent = tidy(raw);
    }
  } catch {
    $("out").textContent = "Something went wrong. Look at the terminal.";
  }
  $("go").disabled = false;
};
</script>
"""


class Handler(BaseHTTPRequestHandler):
    def send(self, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.end_headers()

    def do_GET(self):
        self.send("text/html")
        self.wfile.write(PAGE.encode())

    def do_POST(self):
        # Requiring JSON stops other websites from using your model.
        if self.path != "/ask" or self.headers.get("Content-Type") != "application/json":
            self.send_error(404)
            return
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        question = str(data["question"])[:500]
        strength = min(3.0, max(0.0, float(data["strength"])))
        self.send("text/plain")
        with BUSY:
            for piece in answer(question, strength):
                self.wfile.write(piece.encode())
                self.wfile.flush()

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}"
    print(f"Open {url}   (press Ctrl+C to stop)")
    webbrowser.open(url)
    server.serve_forever()
