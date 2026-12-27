#![doc = include_str!("../README.md")]

mod connection;
mod layout;
mod neat;
mod nn;
mod node;
#[cfg(feature = "visu")]
mod visu;

pub use connection::Connection;
pub use layout::{
    BezierCurve, ControlKind, ControlLink, LayoutEdge, LayoutNode, NetworkLayout, RgbaColor,
    SelfLoopArc, VISUAL_LEGEND, VisualGraph, VisualNode, chop_dashed_2d, chop_polyline_dashed_2d,
};
pub use neat::{NeatContinous, NeatIntermittent, Species};
pub use nn::{MUTATION_COUNT, NN, PLASTICITY_EPS, TopologyStats};
pub use node::{ActFunc, Genre, Node, NodeKey};
#[cfg(feature = "visu")]
pub use visu::visu;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn test_disabled_and_split_connections_not_evaluated() {
        let mut nn = NN::new(1, 1, None, false, 0.5, ActFunc::Identity, &[ActFunc::Identity]);
        let in_k = NodeKey::new(1, 0);
        let out_k = NodeKey::new(2, 0);

        let mut c = Connection::new(in_k, out_k, false);
        c.assign_weight(3.0);
        nn.connections.push((10, c));
        nn.sort_layers();

        let out = nn.process_network(&[2.0])[0];
        assert!((out - 6.0).abs() < 1e-5, "expected 6.0, got {out}");

        // Disable connection -> output must drop to 0.0
        nn.get_connection_mut(10).unwrap().active = false;
        nn.sort_layers();
        let out_disabled = nn.process_network(&[2.0])[0];
        assert!(
            out_disabled.abs() < 1e-5,
            "disabled connection was still evaluated: {out_disabled}"
        );
    }

    #[test]
    fn test_multi_timescale_leaky_nodes() {
        // Compare alpha = 1.0 (instant), alpha = 0.2 (short), alpha = 0.02 (long)
        let make_leaky = |alpha: f32| {
            let mut nn = NN::new(1, 1, None, true, 0.5, ActFunc::Identity, &[ActFunc::Identity]);
            let in_k = NodeKey::new(1, 0);
            let out_k = NodeKey::new(2, 0);
            let mut c = Connection::new(in_k, out_k, false);
            c.assign_weight(1.0);
            nn.connections.push((10, c));
            nn.get_node_mut(&out_k).unwrap().alpha = alpha;
            nn.sort_layers();
            nn
        };

        let mut fast = make_leaky(1.0);
        let mut med = make_leaky(0.2);
        let mut slow = make_leaky(0.02);

        // Pulse input = 1.0 for 5 ticks, then 0.0 for 40 ticks
        for t in 0..45 {
            let x = if t < 5 { 1.0 } else { 0.0 };
            fast.process_network(&[x]);
            med.process_network(&[x]);
            slow.process_network(&[x]);
        }

        let vf = fast.get_outputs()[0];
        let vm = med.get_outputs()[0];
        let vs = slow.get_outputs()[0];
        assert!(vf.abs() < 1e-6, "alpha=1.0 should have zero trace, got {vf}");
        assert!(vs > vm && vm > vf, "expected slow ({vs}) > med ({vm}) > fast ({vf})");
    }

    #[test]
    fn test_gated_state_latch_long_memory() {
        // Input 1 = value to write; Input 2 = gate control (>2.5 -> gate=1, <-2.5 -> gate=0)
        let mut nn = NN::new(2, 1, None, true, 0.5, ActFunc::Identity, &[ActFunc::Identity]);
        let in_val = NodeKey::new(1, 0);
        let in_gate = NodeKey::new(2, 0);
        let out_k = NodeKey::new(3, 0);

        let mut c_val = Connection::new(in_val, out_k, false);
        c_val.assign_weight(1.0);
        nn.connections.push((10, c_val));

        let out_node = nn.get_node_mut(&out_k).unwrap();
        out_node.alpha = 1.0;
        out_node.mem_gater = Some(in_gate);
        nn.sort_layers();

        // Tick 0: open gate (gate input = 3.0 -> value_gate = 1.0) and write +2.5
        let out_write = nn.process_network(&[2.5, 3.0])[0];
        assert!((out_write - 2.5).abs() < 1e-5, "write failed: {out_write}");

        // Ticks 1..=1000: close gate (gate input = -3.0 -> value_gate = 0.0) with noisy value inputs
        for t in 1..=1000 {
            let noise = ((t as f32) * 0.37).sin() * 5.0;
            let out_hold = nn.process_network(&[noise, -3.0])[0];
            assert!(
                (out_hold - 2.5).abs() < 1e-5,
                "latch drifted at tick {t}: {out_hold}"
            );
        }

        // Overwrite with -1.25 when gate opens again
        let out_overwrite = nn.process_network(&[-1.25, 3.0])[0];
        assert!(
            (out_overwrite + 1.25).abs() < 1e-5,
            "overwrite failed: {out_overwrite}"
        );
    }

    #[test]
    fn test_neuromodulated_hebbian_plasticity() {
        // Input 1 = pre, Input 2 = modulator (value in [-1, 1])
        let mut nn = NN::new(2, 1, None, false, 0.5, ActFunc::Identity, &[ActFunc::Identity]);
        nn.set_plasticity(true);
        let in_pre = NodeKey::new(1, 0);
        let in_mod = NodeKey::new(2, 0);
        let out_k = NodeKey::new(3, 0);

        let mut c = Connection::new(in_pre, out_k, false);
        c.assign_weight(1.0);
        c.plasticity = 0.6;
        c.plasticity_decay = 0.01;
        c.modulator = Some(in_mod);
        nn.connections.push((10, c));
        nn.sort_layers();

        // Positive modulator strengthens effective weight over ticks
        let mut prev_out = nn.process_network(&[1.0, 1.0])[0];
        for _ in 0..10 {
            let cur = nn.process_network(&[1.0, 1.0])[0];
            assert!(cur > prev_out, "expected strengthening: {prev_out} -> {cur}");
            prev_out = cur;
        }
        assert!(prev_out > 1.5, "fast weight did not grow meaningfully: {prev_out}");

        // Negative modulator weakens effective weight
        let before_neg = prev_out;
        for _ in 0..15 {
            nn.process_network(&[1.0, -1.0]);
        }
        let after_neg = nn.get_outputs()[0];
        assert!(
            after_neg < before_neg,
            "negative modulator failed to weaken: {before_neg} -> {after_neg}"
        );

        // Reset restores initial baseline behavior
        nn.reset_state();
        let after_reset = nn.process_network(&[1.0, 0.0])[0];
        assert!(
            (after_reset - 1.0).abs() < 1e-5,
            "reset_state did not clear fast weights: {after_reset}"
        );
    }

    #[test]
    fn test_compare_crossover_mutate_prune_and_serde() {
        let mut base = NN::new(
            4,
            2,
            Some((2, 1)),
            true,
            0.75,
            ActFunc::HyperbolicTangent,
            &[ActFunc::HyperbolicTangent, ActFunc::SELU, ActFunc::Sigmoid],
        );
        base.set_plasticity(true);
        base.set_chances(&[100, 30, 15, 10, 5, 5, 5, 10, 20, 15, 5, 15, 10]);

        let mut handler = NeatIntermittent::new(&base, 30, 4);
        for gen_idx in 0..20 {
            for (i, a) in handler.agents.iter_mut().enumerate() {
                a.fitness = (i as f32) * 0.5 + (gen_idx as f32) * 0.1;
            }
            let ins = vec![vec![0.5, -0.2, 0.1, 0.9]; handler.agents.len()];
            handler.forward(&ins);
            handler.speciate();
            handler.next_gen();
            assert_eq!(handler.agents.len(), 30, "population size drifted at gen {gen_idx}");
            if gen_idx == 15 {
                handler.set_pruning(true, 0.35);
            }
            handler.mutate(None);
        }

        // Save/load roundtrip on champion
        let tmp = std::env::temp_dir().join("rusty_neat_test_nn.toml");
        let tmp_str = tmp.to_string_lossy().to_string();
        let mut champ = handler.agents[0].clone();
        champ.reset_state();
        let expected = champ.process_network(&[0.25, -0.5, 0.75, 0.1]).clone();
        champ.save(&tmp_str);

        let mut loaded = NN::new(4, 2, None, false, 0.5, ActFunc::Identity, &[]);
        loaded.load(&tmp_str);
        loaded.reset_state();
        let actual = loaded.process_network(&[0.25, -0.5, 0.75, 0.1]).clone();
        assert_eq!(expected.len(), actual.len());
        for (e, a) in expected.iter().zip(actual.iter()) {
            assert!((e - a).abs() < 1e-5, "save/load mismatch: {e} vs {a}");
        }
        let _ = std::fs::remove_file(&tmp);

        // Continuous ecosystem test
        let mut cont = NeatContinous::new(&base, 20, 4);
        cont.speciate();
        let mut cmap: HashMap<usize, Vec<f32>> = cont
            .agents
            .keys()
            .map(|&k| (k, vec![0.1, 0.2, -0.3, 0.4]))
            .collect();
        cont.check_integrity(&cmap);
        cont.forward(&cmap);
        let child1 = cont.offspring(&0);
        cont.species_assign(&child1);
        let child2 = cont.offspring_with(&0, &1);
        cont.species_assign(&child2);
        let child3 = cont.offspring_asexual(&0);
        cont.species_assign(&child3);
        cmap.insert(child1, vec![0.1, 0.2, -0.3, 0.4]);
        cmap.insert(child2, vec![0.1, 0.2, -0.3, 0.4]);
        cmap.insert(child3, vec![0.1, 0.2, -0.3, 0.4]);
        cont.forward(&cmap);
        assert!(cont.remove(&1).is_some());
        assert_eq!(cont.agents.len(), 22);
    }

    #[cfg(feature = "visu")]
    #[test]
    fn test_visu_memory_and_plasticity() {
        let mut nn = NN::new(2, 1, None, true, 0.5, ActFunc::HyperbolicTangent, &[]);
        nn.set_plasticity(true);
        let in1 = NodeKey::new(1, 0);
        let in2 = NodeKey::new(2, 0);
        let out_k = NodeKey::new(3, 0);
        let mut c = Connection::new(in1, out_k, false);
        c.plasticity = 0.2;
        c.modulator = Some(in2);
        c.gater = Some(in2);
        nn.connections.push((10, c));
        let out_node = nn.get_node_mut(&out_k).unwrap();
        out_node.alpha = 0.05;
        out_node.mem_gater = Some(in2);
        nn.sort_layers();

        let png_path = std::env::temp_dir().join("rusty_neat_visu_test.png");
        let png_str = png_path.to_string_lossy().to_string();
        let svg = visu(&nn, Some(&png_str));
        assert!(svg.contains("<svg"));
        assert!(svg.contains("<path"));
        assert!(png_path.exists());
        let _ = std::fs::remove_file(&png_path);
    }

    #[test]
    fn test_compute_layout_and_inspection_helpers() {
        let mut nn = NN::new(2, 1, None, true, 0.5, ActFunc::HyperbolicTangent, &[]);
        nn.set_plasticity(true);
        let in1 = NodeKey::new(1, 0);
        let in2 = NodeKey::new(2, 0);
        let out_k = NodeKey::new(3, 0);
        let mut c_ff = Connection::new(in1, out_k, false);
        c_ff.assign_weight(1.5);
        c_ff.plasticity = 0.4;
        c_ff.modulator = Some(in2);
        let mut c_self = Connection::new(out_k, out_k, true);
        c_self.assign_weight(0.3);
        nn.connections.push((10, c_ff));
        nn.connections.push((11, c_self));
        nn.sort_layers();
        nn.process_network(&[1.0, 0.5]);

        let layout = nn.compute_layout();
        assert_eq!(layout.nodes.len(), 4);
        assert_eq!(layout.edges.len(), 2);
        assert!(layout.edges.iter().any(|e| e.is_self_loop));
        let vg = nn.build_visual_graph(12);
        assert_eq!(vg.curves.len(), 1);
        assert_eq!(vg.curves[0].points.len(), 13);
        assert_eq!(vg.self_loops.len(), 1);
        assert!(nn.node_value(&out_k).unwrap().abs() > 0.0);
        assert!(nn.conn_fast_weight(10).abs() > 0.0);
    }

    #[test]
    fn test_crossover_preserves_sparse_plasticity() {
        let mut fitter = NN::new(2, 1, None, true, 0.5, ActFunc::HyperbolicTangent, &[]);
        fitter.set_plasticity(true);
        let in0 = NodeKey::new(1, 0);
        let in1 = NodeKey::new(2, 0);
        let out_k = NodeKey::new(3, 0);

        // Edge 10: static on fitter, plastic on other -> must stay static
        let mut c10_f = Connection::new(in0, out_k, false);
        c10_f.plasticity = 0.0;
        let mut c10_o = c10_f.clone();
        c10_o.plasticity = 0.25;

        // Edge 11: plastic on both, averages below PLASTICITY_EPS -> must snap to 0.0
        let mut c11_f = Connection::new(in1, out_k, false);
        c11_f.plasticity = 0.02;
        let mut c11_o = c11_f.clone();
        c11_o.plasticity = -0.02;

        // Edge 12: plastic on fitter, static on other -> inherits fitter's plasticity
        let mut c12_f = Connection::new(NodeKey::new(0, 0), out_k, false);
        c12_f.plasticity = 0.30;
        let mut c12_o = c12_f.clone();
        c12_o.plasticity = 0.0;

        fitter.connections = vec![(10, c10_f), (11, c11_f), (12, c12_f)];
        fitter.fitness = 10.0;
        fitter.sort_layers();

        let mut other = fitter.clone();
        other.connections = vec![(10, c10_o), (11, c11_o), (12, c12_o)];
        other.fitness = 5.0;
        other.sort_layers();

        let child = fitter.crossover(&other);
        let conn = |nn: &NN, id: usize| nn.connections.iter().find(|(k, _)| *k == id).unwrap().1.clone();
        assert_eq!(conn(&child, 10).plasticity, 0.0);
        assert_eq!(conn(&child, 11).plasticity, 0.0);
        assert!((conn(&child, 12).plasticity - 0.30).abs() < 1e-6);

        let vg = child.build_visual_graph(8);
        let purple = vg
            .curves
            .iter()
            .filter(|c| c.color.0 == 188 && c.color.1 == 78 && c.color.2 == 245)
            .count();
        assert_eq!(purple, 1, "only the 1 genuinely plastic edge should render purple");
    }

    #[test]
    fn test_fixed_species_and_register_new_species() {
        let proto = NN::new(2, 1, None, true, 0.5, ActFunc::HyperbolicTangent, &[]);
        let mut neat = NeatContinous::new(&proto, 4, 2);
        neat.species_table.clear();
        for k in 0..4 {
            let sid = if k < 2 { 1 } else { 2 };
            neat.assign_fixed_species(k, sid);
        }
        assert_eq!(neat.species_table.len(), 2);
        assert_eq!(neat.agents[&0].species, 1);
        assert_eq!(neat.agents[&2].species, 2);

        let child = neat.offspring_asexual(&0);
        neat.assign_fixed_species(child, 1);
        assert_eq!(neat.agents[&child].species, 1);
        assert_eq!(neat.species_table[&1].size, 3);

        let new_sid = neat.register_new_species(child);
        assert_eq!(new_sid, 3);
        assert_eq!(neat.agents[&child].species, 3);
        assert_eq!(neat.species_table[&1].size, 2);
        assert_eq!(neat.species_table[&3].size, 1);
    }

    #[test]
    fn test_expand_io_preserves_legacy_circuit() {
        // Legacy 16 -> 5 layout with size_free = (0, 0), outputs at 17..=21, and a colliding hidden node at 25.
        let mut legacy = NN::new(
            16,
            5,
            Some((0, 0)),
            true,
            0.65,
            ActFunc::HyperbolicTangent,
            &[ActFunc::HyperbolicTangent, ActFunc::Identity],
        );
        let h_key = NodeKey::new(25, 0);
        legacy
            .nodes
            .push((h_key, Node::new_with_alpha(Genre::Hidden, &ActFunc::HyperbolicTangent, 0.45)));
        legacy.nodes.sort_by_key(|(k, _)| *k);

        let mut c1 = Connection::new(NodeKey::new(1, 0), h_key, false);
        c1.assign_weight(1.7);
        c1.gater = Some(NodeKey::new(2, 0));
        c1.plasticity = 0.25;
        c1.modulator = Some(NodeKey::new(3, 0));
        let mut c2 = Connection::new(h_key, NodeKey::new(17, 0), false);
        c2.assign_weight(-1.4);
        let mut c3 = Connection::new(NodeKey::new(0, 0), NodeKey::new(19, 0), false);
        c3.assign_weight(0.8);
        let mut c4 = Connection::new(NodeKey::new(4, 0), NodeKey::new(21, 0), false);
        c4.assign_weight(1.1);
        legacy.connections = vec![(40, c1), (41, c2), (42, c3), (43, c4)];
        legacy.get_node_mut(&NodeKey::new(17, 0)).unwrap().mem_gater = Some(NodeKey::new(5, 0));
        legacy.sort_layers();
        legacy.compile();

        let mut expanded = legacy.clone();
        expanded.expand_io(22, 7, (4, 4), &ActFunc::HyperbolicTangent);

        assert_eq!(expanded.size, (23, 7));
        assert_eq!(expanded.size_free, (4, 4));
        assert_eq!(expanded.get_outputs().len(), 7);
        // Ensure no hidden node stayed inside the new I/O reserved range [0, 38)
        for (k, n) in &expanded.nodes {
            if n.genre == Genre::Hidden {
                assert!(k.sconn >= 38, "hidden node {k:?} still collides with expanded I/O range");
            }
        }

        let in16: [f32; 16] = [
            0.7, 0.3, -0.4, 0.2, 0.8, -0.6, 0.5, 0.1, -0.2, 0.4, 0.9, -0.3, 0.2, 0.6, -0.5, 0.1,
        ];
        let mut in22 = [0.0f32; 22];
        in22[..16].copy_from_slice(&in16);

        for tick in 0..3 {
            let o_old = legacy.process_network(&in16).clone();
            let o_new = expanded.process_network(&in22).clone();
            for i in 0..5 {
                assert!(
                    (o_old[i] - o_new[i]).abs() < 1e-6,
                    "tick {tick} output[{i}] diverged: {} vs {}",
                    o_old[i],
                    o_new[i]
                );
            }
        }
    }

    #[test]
    fn test_optimize_structure_and_auto_prune_preserve_active_circuits() {
        let mut nn = NN::new(
            4,
            2,
            Some((0, 0)),
            true,
            0.5,
            ActFunc::HyperbolicTangent,
            &[ActFunc::HyperbolicTangent, ActFunc::Identity],
        );
        nn.set_plasticity(true);

        let in1 = NodeKey::new(1, 0);
        let in2 = NodeKey::new(2, 0);
        let in3 = NodeKey::new(3, 0);
        let in4 = NodeKey::new(4, 0);
        let out0 = NodeKey::new(5, 0);
        let out1 = NodeKey::new(6, 0);

        let h_relay1 = NodeKey::new(40, 0);
        let h_relay2 = NodeKey::new(41, 0);
        let h_dead = NodeKey::new(42, 0);
        let h_gate = NodeKey::new(43, 0);
        let h_mod = NodeKey::new(44, 0);
        let h_rec = NodeKey::new(45, 0);

        nn.nodes.push((h_relay1, Node::new(Genre::Hidden, &ActFunc::Identity)));
        nn.nodes.push((h_relay2, Node::new(Genre::Hidden, &ActFunc::Identity)));
        nn.nodes.push((h_dead, Node::new(Genre::Hidden, &ActFunc::HyperbolicTangent)));
        nn.nodes.push((h_gate, Node::new(Genre::Hidden, &ActFunc::HyperbolicTangent)));
        nn.nodes.push((h_mod, Node::new(Genre::Hidden, &ActFunc::HyperbolicTangent)));
        nn.nodes.push((h_rec, Node::new(Genre::Hidden, &ActFunc::HyperbolicTangent)));
        nn.nodes.sort_by_key(|(k, _)| *k);

        let mk_c = |from, to, w, active, rec| {
            let mut c = Connection::new(from, to, rec);
            c.assign_weight(w);
            c.active = active;
            c
        };

        // 1. Identity relay chain: in1 -> h_relay1 (1.5) -> h_relay2 (0.8) -> out0 (1.0) => eff weight 1.2
        // 2. Disabled fossil connection
        // 3. Dead-end hidden node in2 -> h_dead (no outgoing edge)
        // 4. Recurrent connection targeting raw Input pin with no outgoing path (in2 -> in3, wait in3 unused)
        // 5. Active gated + modulated + recurrent circuit driving out1
        let mut c_mod_edge = mk_c(in2, out1, 1.1, true, false);
        c_mod_edge.gater = Some(h_gate);
        c_mod_edge.plasticity = 0.25;
        c_mod_edge.modulator = Some(h_mod);

        nn.connections = vec![
            (10, mk_c(in1, h_relay1, 1.5, true, false)),
            (11, mk_c(h_relay1, h_relay2, 0.8, true, false)),
            (12, mk_c(h_relay2, out0, 1.0, true, false)),
            (13, mk_c(in1, out0, 2.0, false, false)),       // fossil disabled
            (14, mk_c(in2, h_dead, 1.4, true, false)),       // dead-end branch
            (15, mk_c(h_rec, in3, 0.9, true, true)),         // dead -> Input recurrent
            (16, mk_c(in4, h_gate, 0.9, true, false)),       // gate provider
            (17, mk_c(in4, h_mod, -0.7, true, false)),       // modulator provider
            (18, mk_c(in2, h_rec, 0.6, true, true)),         // recurrent state node
            (19, mk_c(h_rec, out1, 0.5, true, false)),       // recurrent path to out1
            (20, c_mod_edge),                                // gated + modulated edge
        ];
        nn.connections.sort_by_key(|(id, _)| *id);
        nn.sort_layers();
        nn.compile();

        let test_in = [0.6, -0.4, 0.2, 0.8];
        let mut before = nn.clone();
        before.reset_state();
        let o_before = before.process_network(&test_in).clone();

        let mut opt = nn.clone();
        let mut safety = 0;
        let mut next_id = 100usize;
        while let Some(_repl) = opt.optimize_structure(0.015) {
            opt.correct_keys(next_id, 0);
            next_id += 1;
            opt.compile();
            safety += 1;
            assert!(safety < 10, "relay collapse loop did not terminate");
        }
        // Final cleanup pass after key correction
        let _ = opt.optimize_structure(0.015);
        opt.reset_state();
        let o_after = opt.process_network(&test_in).clone();

        let stats = opt.topology_stats();
        assert_eq!(stats.disabled_conns, 0, "disabled fossils must be removed");
        assert!(opt.get_node(&h_dead).is_none(), "dead-end hidden node must be pruned");
        assert!(opt.get_node(&h_relay1).is_none(), "identity relay 1 must collapse");
        assert!(opt.get_node(&h_relay2).is_none(), "identity relay 2 must collapse");
        assert!(opt.get_node(&h_gate).is_some(), "active gater node must be preserved");
        assert!(opt.get_node(&h_mod).is_some(), "active modulator node must be preserved");
        assert!(opt.get_node(&h_rec).is_some(), "active recurrent node must be preserved");
        assert!(
            !opt.connections.iter().any(|(_, c)| c.to == in3),
            "dead recurrent edge targeting Input pin must be pruned"
        );
        assert!(
            (o_before[0] - o_after[0]).abs() < 1e-4 && (o_before[1] - o_after[1]).abs() < 1e-4,
            "optimize_structure changed network output: {o_before:?} vs {o_after:?}"
        );

        // Verify valid_rec_pair no longer allows targeting Genre::Input
        let mut neat = NeatContinous::new(&opt, 4, 2);
        neat.set_auto_prune(true, 0.25);
        for _ in 0..80 {
            neat.mutate(&0);
        }
        for (_, c) in &neat.agents[&0].connections {
            if c.recurrent {
                let to_genre = neat.agents[&0].get_node(&c.to).unwrap().genre;
                assert_ne!(
                    to_genre,
                    Genre::Input,
                    "new recurrent mutations must not target Genre::Input pins"
                );
            }
        }
    }
}
