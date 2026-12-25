# rusty_neat

[![License](https://img.shields.io/badge/License-GPL--3.0-blue)](https://github.com/HVisMyLife/rusty_neat/blob/master/LICENSE.md)
[![crates.io](https://img.shields.io/crates/v/rusty_neat.svg)](https://docs.rs/crate/rusty_neat/latest)

Fast neuroevolution of augmenting topologies (NEAT) with multi-timescale memory, gated state latches, and optional neuromodulated Hebbian plasticity.

Innovation numbers aren't generation-specific; a global lookup map assigns consistent innovation IDs to matching `(from, to, recurrent)` edges, keeping both intermittent and continuous evolution compact and stable.

## Network visual representation 
Image generation is behind the `"visu"` feature (`svg`, `png`, `jpg` derived from path extension):
- Red connections: feedforward, Blue: recurrent, Purple: plastic (`plasticity != 0`).
- Cyan outer ring on a node: leaky integrator (`alpha < 1.0`).
- Gold outer ring + gold link: GRU-lite gated state latch (`mem_gater`).
- Green link: multiplicative connection gater (`gater`); Magenta link: neuromodulator (`modulator`).
- Node `0` is bias.
![.](https://github.com/HVisMyLife/rusty_neat/blob/master/data/nn.png)

## Features
- **Compiled zero-allocation forward schedule**: contiguous node/edge arrays compiled into CSR layers for high-throughput evaluation.
- **Short & long-term memory**:
  - **Multi-timescale leaky nodes** (`node.alpha` in `[0.001, 1.0]`): per-node evolvable time constants.
  - **GRU-lite gated state latch** (`node.mem_gater`): effective update rate `alpha * gater.value_gate`; holds exact state with zero decay across hundreds/thousands of ticks when closed.
  - **Neuromodulated Hebbian fast-weights** (`nn.set_plasticity(true)`): optional sparse lifetime synaptic adaptation gated by a modulator node (`connection.modulator`). Plasticity magnitudes below `PLASTICITY_EPS` (`0.015`) are treated as static (`0.0`), crossover never contaminates static fitter edges, and pruning scrubs vestigial micro-plasticity.
- **Two handlers**: `NeatIntermittent` (generation-based with species elitism, parsimony, and stagnation handling) and `NeatContinous` (real-time ecosystem evolution with `offspring`, `offspring_with`, `offspring_asexual`, `assign_fixed_species`, `register_new_species`, `species_distance_to_rep`, and `remove`).
- **Pruning (switchable)** and **Expandable I/O topology**.

## Example usage:

```rust
    #[cfg(feature = "visu")]
    use std::fs;
    use std::io::Write;
    
    use rusty_neat::{NN, ActFunc, visu};
    use rusty_neat::NeatIntermittent;
    
    fn main() {
        let gens = 100;
        let size = 10;
        let mut nn = NN::new(2, 2, Some((1,1)), true, 0.75, ActFunc::HyperbolicTangent, 
            &[ActFunc::HyperbolicTangent, ActFunc::SELU, ActFunc::Sigmoid] );
        nn.set_chances(&[0, 20, 5, 10, 3, 0, 0, 0]);
        let mut handler = NeatIntermittent::new(&nn, size, 5);
        let _ = fs::create_dir("out");
    
        handler.species_amount = 2;
    
        handler.agents.iter_mut().for_each(|a| a.fitness = 100. );
        handler.forward(&vec![vec![1.;2]; size]);
        handler.add_input();
        handler.add_output(&ActFunc::HyperbolicTangent);
    
        for i in 0..gens {
            handler.speciate();
            handler.next_gen();
            handler.mutate(None);
            handler.forward(&vec![vec![1.;3]; handler.agents.len()]);
            println!("g:{}", i)
        }
        handler.agents.iter().enumerate().for_each(|(i, a)| {
            visu(a, Some(&format!("out/{}.svg", i)));
            a.save(&format!("out/{}.toml", i));
            let mut file = fs::File::create(
                &("out/nn".to_string() + &i.to_string() + ".toml")).unwrap();
            file.write_all(format!("{:?}", a).as_bytes()).unwrap();
        } );
    
        handler.set_pruning(true, 0.33);
        println!("M");
        for i in 0..gens {
            handler.speciate();
            handler.mutate(None);
            handler.forward(&vec![vec![1.;3]; handler.agents.len()]);
            println!("r:{}", i)
        }
    
        handler.agents.iter().enumerate().for_each(|(i, a)| {
            visu(a, Some(&format!("out/{}.svg", i)));
            visu(a, Some(&format!("out/{}.png", i)));
            let mut file = fs::File::create(
                &("out/nn".to_string() + &i.to_string() + "_pruned.toml")).unwrap();
            file.write_all(format!("{:?}", a).as_bytes()).unwrap();
        } );
    }

```

Possible mutations, order, and default chances (`MUTATION_COUNT = 13`):

0. `200` => modify a connection's weight
1. `20`  => add new random connection
2. `5`   => add new random node (split active connection)
3. `10`  => add gating node to connection
4. `3`   => remove gating node from connection
5. `0`   => enable disabled connection
6. `0`   => disable active connection
7. `4`   => change hidden node's activation function
8. `15`  => mutate node leak rate `alpha` (when `recurrence == true`)
9. `8`   => add memory latch gater `mem_gater` (when `recurrence == true`)
10. `2`  => remove `mem_gater` (when `recurrence == true`)
11. `0`  => mutate connection Hebbian plasticity (auto-enabled as `8` by `set_plasticity(true)`, sparse ~15-25%)
12. `0`  => mutate connection neuromodulator (auto-enabled as `6` by `set_plasticity(true)`, prefers already-plastic edges)

Struct `NN` supports serialization and deserialization through `serde`.
