# Changelog

All notable changes to this project are documented here. The format loosely
follows [Keep a Changelog](https://keepachangelog.com/).

## [0.5.0] - 2024-12-18
### Added
- `trainable_report` and a richer `loraflux inspect` output.
- Adapter metadata (base model + resolved target modules) saved alongside weights.

### Fixed
- `merge()` accumulates in fp32 to avoid drift on fp16 base weights.
- Injection is idempotent — re-wrapping an existing `LoRALinear` is a no-op.

## [0.3.0] - 2024-10-08
### Added
- Optional safetensors backend for adapter save/load.
- Config validation for `train_bias`, `dropout`, `r`, `alpha`.

## [0.2.0] - 2024-07-22
### Added
- Architecture presets, merge/export, CLI, public `__init__` API.

## [0.1.0] - 2024-03
### Added
- `LoRALinear`, suffix-based injection, first tests.
