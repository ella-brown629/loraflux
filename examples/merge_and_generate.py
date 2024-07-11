"""Merge a trained adapter back into the base model and sample from it."""
import argparse

from loraflux.runner import run_merge


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="gpt2")
    ap.add_argument("--adapter", default="out/gpt2-lora")
    ap.add_argument("--out", default="out/gpt2-merged")
    args = ap.parse_args()

    run_merge(args.base, args.adapter, args.out)
    print(f"merged model written to {args.out}")

    # Quick sanity generation (requires transformers at runtime).
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.out)
    model = AutoModelForCausalLM.from_pretrained(args.out)
    ids = tok("Once upon a time", return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=40)
    print(tok.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
