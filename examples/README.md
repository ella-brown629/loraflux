# Examples

These scripts assume the package is installed (`pip install -e .`) and that you
have a small JSONL dataset with one `{"text": "..."}` object per line.

| script | what it does |
|--------|--------------|
| `finetune_gpt2.py` | LoRA-finetune GPT-2 from a YAML config |
| `merge_and_generate.py` | fold the adapter back in and sample text |

```bash
python examples/finetune_gpt2.py --config configs/lora_gpt2.yaml
python examples/merge_and_generate.py --adapter out/gpt2-lora
```

Tip: start with `loraflux inspect configs/lora_gpt2.yaml` to see how few
parameters you're actually training.
