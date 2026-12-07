'''Llama Summarizer (batch)

LLM-based abstractive summarizer. Loops through every .txt subtitle file in a folder
and saves one summary per file. Mirrors the TF-IDF script (same input reading, same
CLI, same sentence-count target) so the two methods can be compared fairly.

Setup (PowerShell, from this folder):
    python -m pip install openai python-dotenv
    notepad .env        # put this single line in it, then save:
                        # SCI_LLM_API_KEY=sk-your-real-key

Usage:
    python llama_summarizer.py --list-models
    python llama_summarizer.py --model "<id>" -n 10
    python llama_summarizer.py --model "<id>" --prompt-style simple
'''

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# Load .env from the same folder as this script (not whatever folder you ran from).
# override=True so .env wins over stale variables already set in the shell.
# utf-8-sig tolerates the BOM that some Windows tools add to the first line.
load_dotenv(Path(__file__).resolve().parent / ".env", override=True, encoding="utf-8-sig")

DEFAULT_INPUT = Path(r"C:\Users\Pami Banerjee\OneDrive\NLP\.venv movie-tf-idf\data\subtitles")
DEFAULT_OUTPUT_DIR_PARENT = Path(r"C:\Users\Pami Banerjee\OneDrive\NLP\.venv movie-tf-idf\data")
DEFAULT_BASE_URL = "https://ol.sci.pitt.edu"

# Fixed for reproducibility / to remove sampling as a confound
TEMPERATURE = 0
SEED = 42

# "detailed": system prompt + "exactly N sentences" instruction
SYSTEM_PROMPT = (
    "You summarize movie and TV show transcripts. "
    "Base the summary ONLY on the subtitle text you are given. Do not use outside "
    "knowledge about the title, even if you recognize it. "
    "Output plain prose only: no title, no preamble, no bullet points, no headings."
)

# "simple": the plain one-shot prompt, no system prompt, no sentence-count constraint
SIMPLE_PROMPT = "Generate a summary of the movie given this subtitle text: "


def clean_key(raw):
    '''Strip whitespace and stray quotes from the API key.'''
    return (raw or "").strip().strip('"').strip("'").strip()


def read_subtitle(path):
    # Same reader as the TF-IDF script
    with open(path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]


def chunk_lines(lines, max_chars):
    '''Split subtitle lines into chunks that each fit under max_chars.'''
    chunks, current, size = [], [], 0
    for line in lines:
        if current and size + len(line) + 1 > max_chars:
            chunks.append("\n".join(current))
            current, size = [], 0
        current.append(line)
        size += len(line) + 1
    if current:
        chunks.append("\n".join(current))
    return chunks


def chat(client, model, user_prompt, max_tokens, system_prompt=None, retries=3):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    for attempt in range(1, retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=TEMPERATURE,
                seed=SEED,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt == retries:
                raise
            wait = 5 * 2 ** (attempt - 1)
            print(f"    API error ({e}); retrying in {wait}s...")
            time.sleep(wait)


def llm_summarize(client, model, lines, num_sentences, max_chars, style):
    text = "\n".join(lines)

    if style == "simple":
        system_prompt = None
        single_prompt = SIMPLE_PROMPT + "\n" + text
        chunk_prompt = lambda chunk: SIMPLE_PROMPT + "\n" + chunk
        combine_prompt = lambda combined: (
            "These are summaries of consecutive sections of one movie. "
            "Combine them into a single summary of the movie.\n\n" + combined
        )
    else:
        system_prompt = SYSTEM_PROMPT
        single_prompt = (
            f"Summarize the following in exactly {num_sentences} sentences."
            f"\n\nSUBTITLES:\n{text}"
        )
        chunk_prompt = lambda chunk: (
            "Summarize this section of a longer transcript in 5 sentences, "
            f"covering the key events and characters.\n\nSUBTITLES:\n{chunk}"
        )
        combine_prompt = lambda combined: (
            "These are summaries of consecutive sections of one transcript. "
            f"Combine them into a single summary of exactly {num_sentences} sentences."
            f"\n\nSECTION SUMMARIES:\n{combined}"
        )

    # Short enough: single call
    if len(text) <= max_chars:
        return chat(client, model, single_prompt, max_tokens=800, system_prompt=system_prompt)

    # Too long for the context window: map-reduce
    chunks = chunk_lines(lines, max_chars)
    print(f"  Long input -> {len(chunks)} chunks")
    notes = []
    for i, chunk in enumerate(chunks, 1):
        print(f"    chunk {i}/{len(chunks)}")
        notes.append(chat(client, model, chunk_prompt(chunk),
                          max_tokens=500, system_prompt=system_prompt))

    combined = "\n\n".join(notes)
    return chat(client, model, combine_prompt(combined),
                max_tokens=800, system_prompt=system_prompt)


def summarize_file(client, model, path, output_dir, num_sentences, max_chars, style):
    """Returns (status, seconds). status is 'saved' or 'empty'."""
    start = time.time()
    lines = read_subtitle(path)
    if not lines:
        return "empty", 0.0

    summary = llm_summarize(client, model, lines, num_sentences, max_chars, style)

    output_file = output_dir / f"{path.stem}_summary.txt"
    output_file.write_text(summary, encoding="utf-8")
    return "saved", time.time() - start


def parse_args():
    parser = argparse.ArgumentParser(description="Batch Llama summarizer for subtitle files.")
    parser.add_argument("-i", "--input-dir", type=Path, default=DEFAULT_INPUT,
                        help="folder containing subtitle .txt files")
    parser.add_argument("-o", "--output-dir", type=Path, default=None,
                        help="folder where summaries are saved "
                             "(default: output_summaries_llama or output_summaries_llama_simple)")
    parser.add_argument("-n", "--num-sentences", type=int, default=8,
                        help="number of sentences per summary, detailed style only (default: 8)")
    parser.add_argument("--prompt-style", choices=["detailed", "simple"], default="detailed",
                        help="detailed = system prompt + exactly N sentences; "
                             "simple = 'Generate a summary of the movie given this subtitle text: '")
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL"),
                        help="model id (or set LLM_MODEL)")
    parser.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL,
                        help=f"OpenAI-compatible endpoint (default: {DEFAULT_BASE_URL})")
    parser.add_argument("--max-chars", type=int, default=24000,
                        help="max subtitle characters per API call before chunking (default: 24000, ~6k tokens)")
    parser.add_argument("--workers", type=int, default=4,
                        help="files summarized in parallel (default: 4; use 1 for sequential)")
    parser.add_argument("--timeout", type=float, default=180,
                        help="seconds to wait for one API call before giving up (default: 180)")
    parser.add_argument("--overwrite", action="store_true",
                        help="redo files that already have a summary (default: skip them)")
    parser.add_argument("--limit", type=int, default=None,
                        help="only process the first N files (handy for quick tests)")
    parser.add_argument("--list-models", action="store_true",
                        help="print available model ids and exit")
    return parser.parse_args()


def main():
    args = parse_args()

    # --- API key: read once from SCI_LLM_API_KEY, never overwritten ---
    api_key = clean_key(os.environ.get("SCI_LLM_API_KEY"))
    if not api_key:
        sys.exit("Error: SCI_LLM_API_KEY not found. Put SCI_LLM_API_KEY=sk-... in the .env "
                 "file next to this script.")
    if not api_key.startswith("sk-"):
        sys.exit(f"Error: the key doesn't start with 'sk-' (starts with {api_key[:3]!r}, "
                 f"length {len(api_key)}). Check the .env file: it probably still holds "
                 "a placeholder or has extra characters.")

    # --- Base URL: sanity check for leftover placeholder values ---
    base_url = args.base_url.strip().strip('"').strip("'")
    if "<" in base_url or not base_url.startswith("http"):
        print(f"Warning: ignoring bad base URL {base_url!r}; using {DEFAULT_BASE_URL}")
        base_url = DEFAULT_BASE_URL

    client = OpenAI(base_url=base_url, api_key=api_key,
                    timeout=args.timeout, max_retries=0)  # chat() does its own retries

    if args.list_models:
        print(f"Base URL: {base_url} | key: {api_key[:3]}...{api_key[-4:]}")
        for m in client.models.list():
            print(m.id)
        return

    if not args.model:
        sys.exit("Error: provide --model or set LLM_MODEL (use --list-models to see options).")
    if not args.input_dir.is_dir():
        sys.exit(f"Error: input folder not found: {args.input_dir}")

    files = sorted(args.input_dir.glob("*.txt"))
    if not files:
        sys.exit(f"Error: no .txt files found in {args.input_dir}")

    output_dir = args.output_dir
    if output_dir is None:
        suffix = "_simple" if args.prompt_style == "simple" else ""
        output_dir = DEFAULT_OUTPUT_DIR_PARENT / f"output_summaries_llama{suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(files)} subtitle files in {args.input_dir}")
    print(f"Base URL: {base_url}")
    print(f"Model: {args.model} | style={args.prompt_style} | "
          f"temperature={TEMPERATURE} | seed={SEED}")
    if args.limit:
        files = files[:args.limit]

    todo = [f for f in files
            if args.overwrite or not (output_dir / f"{f.stem}_summary.txt").exists()]
    print(f"{len(files) - len(todo)} already done, {len(todo)} to process "
          f"with {args.workers} worker(s)")

    done, failed = 0, []
    start = time.time()
    try:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(summarize_file, client, args.model, p, output_dir,
                                   args.num_sentences, args.max_chars, args.prompt_style): p
                       for p in todo}
            for n, fut in enumerate(as_completed(futures), 1):
                path = futures[fut]
                try:
                    status, secs = fut.result()
                    if status == "saved":
                        done += 1
                        print(f"[{n}/{len(todo)}] Saved {path.stem} ({secs:.0f}s)")
                    else:
                        print(f"[{n}/{len(todo)}] Skipped empty file {path.name}")
                except Exception as e:  # keep going if one file fails
                    failed.append(path.name)
                    print(f"[{n}/{len(todo)}] FAILED {path.name}: {e}")
    except KeyboardInterrupt:
        print("\nInterrupted. Finished files are saved; rerun to resume.")
        os._exit(1)  # don't wait for in-flight requests

    print(f"\nElapsed: {(time.time() - start) / 60:.1f} min")
    if failed:
        print(f"{len(failed)} failed (rerun to retry them): {', '.join(failed)}")
    print(f"Done. {done} new summaries saved to {output_dir}")


if __name__ == "__main__":
    main()