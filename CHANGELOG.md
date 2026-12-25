# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-12

### Added
- Compiled zero-allocation CSR evaluation schedule (`CompiledNet`) and `forward_flat` for high-throughput network execution.
- Multi-timescale leaky integration (`Node::alpha` in `[0.001, 1.0]`) and GRU-lite gated state latches (`Node::mem_gater`) for both short- and long-term zero-decay memory.
- Optional neuromodulated Hebbian fast-weights (`NN::set_plasticity`, `Connection::plasticity`, `Connection::plasticity_decay`, `Connection::modulator`) for lifetime adaptation.
- Ecosystem & faction lifecycle helpers in `NeatContinous`: `remove`, `forward_one`, `offspring_with`, `offspring_asexual`, `set_plasticity`.
- Species champion elitism, parsimony adjustment, stagnation handling, and exact population-size apportionment in `NeatIntermittent::next_gen`.
- Comprehensive unit test suite covering memory timescales, 1000-tick gated latch hold, neuromodulated plasticity, mutations/pruning, speciation, and serde roundtrips.

### Changed
- Replaced per-node `HashSet`s and `HashMap` hot paths with sorted `Vec` storage and `FxHashMap` innovation/species tables.
- Fixed bugs where disabled/split connections were still evaluated, `set_chances` truncated past index 5, weight perturbation decayed to zero, offspring inherited live parent node state, and `visu` reloaded system fonts on every call.

## [0.2.4] - 2026-02-13

### Changed

- Upgrade dependencies: Rand, Rayon.
- Updated README code to pass test.
