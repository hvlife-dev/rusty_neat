use rand::prelude::*;
use rand_distr::{Distribution, Normal, weighted::WeightedIndex};
use serde::{Deserialize, Serialize};
use std::{
    fmt,
    fs::File,
    io::{Read, Write},
};

use crate::{
    connection::Connection,
    node::{ActFunc, Genre, Node, NodeKey},
};

pub const MUTATION_COUNT: usize = 13;
/// Minimum absolute Hebbian plasticity magnitude considered active/plastic.
pub const PLASTICITY_EPS: f32 = 0.015;

/// Summary of a network's topology and active plasticity/memory features.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TopologyStats {
    pub total_nodes: usize,
    pub hidden_nodes: usize,
    pub active_conns: usize,
    pub disabled_conns: usize,
    pub plastic_conns: usize,
    pub modulated_conns: usize,
    pub recurrent_conns: usize,
    pub gated_conns: usize,
    pub leaky_nodes: usize,
    pub latch_nodes: usize,
}

#[derive(Clone, Default)]
struct EvalNode {
    node_idx: u32,
    conn_start: u32,
    conn_end: u32,
    act_func: ActFunc,
    alpha: f32,
    mem_gater_idx: u32, // no_gate_idx if none
}

impl Default for ActFunc {
    fn default() -> Self {
        Self::HyperbolicTangent
    }
}

#[derive(Clone)]
struct EvalConn {
    src_idx: u32,     // node_idx if feedforward, n_nodes + node_idx if recurrent
    gater_idx: u32,   // gater node index, or no_gate_idx (where values_gate == 1.0)
    weight: f32,
    plastic_idx: u32, // u32::MAX if non-plastic
}

#[derive(Clone)]
struct PlasticConn {
    fast_idx: u32,
    src_idx: u32,
    to_idx: u32,
    modulator_idx: u32, // bias_idx if unmodulated (mod = 1.0)
    eta: f32,
    decay: f32,
}

#[derive(Clone, Default)]
struct CompiledNet {
    ready: bool,
    n_nodes: usize,
    node_keys: Vec<NodeKey>,
    bias_idx: u32,
    input_indices: Vec<u32>,
    output_indices: Vec<u32>,
    /// Unified state buffer: [0..n_nodes] = current values, [n_nodes..2*n_nodes] = old values.
    state: Vec<f32>,
    /// Length n_nodes + 1; last element [n_nodes] is always 1.0 (sentinel for ungated edges).
    values_gate: Vec<f32>,
    fast_weights: Vec<f32>,
    plastic_conn_ids: Vec<usize>,
    eval_nodes: Vec<EvalNode>,
    eval_conns: Vec<EvalConn>,
    plastic_conns: Vec<PlasticConn>,
}

/// NEAT network representation.
#[derive(Clone, Serialize, Deserialize)]
pub struct NN {
    /// Nodes sorted by `NodeKey`.
    pub nodes: Vec<(NodeKey, Node)>,
    /// Connections sorted by innovation ID.
    pub connections: Vec<(usize, Connection)>,
    /// All nodes are layered for calculations and visualization.
    pub layer_order: Vec<Vec<NodeKey>>,
    /// Orphaned nodes (without active incoming path).
    pub idle: Vec<NodeKey>,
    /// Incremented after mutate.
    pub generation: usize,
    /// Amount of input (including bias) and output nodes.
    pub size: (usize, usize),
    /// Leftover reserved space for inputs and outputs.
    pub size_free: (usize, usize),

    outputs: Vec<f32>,

    /// Chances for mutations to happen; sum does NOT need to equal 100.
    /// Indices:
    /// 0: weight, 1: conn_add, 2: node_add, 3: gater_add, 4: gater_rem,
    /// 5: conn_enable, 6: conn_disable, 7: node_func, 8: node_alpha,
    /// 9: mem_gater_add, 10: mem_gater_rem, 11: conn_plasticity, 12: conn_modulator
    chances: [usize; MUTATION_COUNT],
    pruning: (bool, f32),
    /// Whether recurrent connections and node memory timescales are enabled, and
    /// smoothing factor for input node recurrent trace:
    /// `value_old = value_old * (1. - recurrence.1) + value * recurrence.1`
    pub recurrence: (bool, f32),
    /// Whether neuromodulated Hebbian fast-weights are enabled.
    #[serde(default)]
    pub plasticity: bool,
    /// Default activation function for new hidden/output nodes.
    pub function_io: ActFunc,
    /// Vector of functions that can appear during mutations.
    pub functions_allowed: Vec<ActFunc>,
    /// Higher fitness gives higher chance to become parent during crossover.
    pub fitness: f32,
    /// Species ID.
    pub species: usize,
    pub active: bool,

    #[serde(skip)]
    pub(crate) elite_shield: bool,
    #[serde(skip)]
    compiled: CompiledNet,
}

impl NN {
    /// `add_space` - how much space to reserve for future `add_input`/`add_output`.
    pub fn new(
        input_count: usize,
        output_count: usize,
        add_space: Option<(usize, usize)>,
        recurrence: bool,
        new_data_weight_rec: f32,
        function_io: ActFunc,
        functions_allowed: &[ActFunc],
    ) -> Self {
        let add_space = add_space.unwrap_or((0, 0));
        let mut nodes = Vec::with_capacity(1 + input_count + output_count);

        nodes.push((NodeKey::new(0, 0), Node::new(Genre::Input, &ActFunc::None))); // bias node
        for i in 1..=input_count {
            nodes.push((NodeKey::new(i, 0), Node::new(Genre::Input, &ActFunc::None)));
        }
        let out_start = input_count + 1 + add_space.0;
        for i in out_start..out_start + output_count {
            nodes.push((NodeKey::new(i, 0), Node::new(Genre::Output, &function_io)));
        }
        // Nodes are naturally in strictly increasing NodeKey order.

        let fn_chance = if functions_allowed.len() > 1 { 4 } else { 0 };
        let (alpha_chance, mg_add, mg_rem) = if recurrence { (15, 8, 2) } else { (0, 0, 0) };
        let chances = [
            200, 20, 5, 10, 3, 0, 0, fn_chance, alpha_chance, mg_add, mg_rem, 0, 0,
        ];

        let mut s = Self {
            nodes,
            connections: Vec::new(),
            layer_order: Vec::new(),
            idle: Vec::new(),
            generation: 0,
            size: (input_count + 1, output_count),
            size_free: add_space,
            outputs: vec![0.0; output_count],
            chances,
            pruning: (false, 0.33),
            recurrence: (recurrence, new_data_weight_rec),
            plasticity: false,
            function_io,
            functions_allowed: functions_allowed.to_vec(),
            fitness: 0.0,
            species: 0,
            active: true,
            elite_shield: false,
            compiled: CompiledNet::default(),
        };
        s.sort_layers();
        s
    }

    #[inline]
    pub fn node_index(&self, key: &NodeKey) -> Option<usize> {
        self.nodes.binary_search_by_key(key, |(k, _)| *k).ok()
    }

    #[inline]
    pub fn get_node(&self, key: &NodeKey) -> Option<&Node> {
        self.node_index(key).map(|idx| &self.nodes[idx].1)
    }

    #[inline]
    pub fn get_node_mut(&mut self, key: &NodeKey) -> Option<&mut Node> {
        self.node_index(key).map(|idx| &mut self.nodes[idx].1)
    }

    /// Reads the live node value (from compiled state if up-to-date, otherwise stored node value).
    #[inline]
    pub fn node_value(&self, key: &NodeKey) -> Option<f32> {
        self.node_index(key).map(|idx| {
            if self.compiled.ready && idx < self.compiled.n_nodes {
                self.compiled.state[idx]
            } else {
                self.nodes[idx].1.value
            }
        })
    }

    /// Reads the live node gate value (from compiled state if up-to-date, otherwise stored gate value).
    #[inline]
    pub fn node_gate(&self, key: &NodeKey) -> Option<f32> {
        self.node_index(key).map(|idx| {
            if self.compiled.ready && idx < self.compiled.n_nodes {
                self.compiled.values_gate[idx]
            } else {
                self.nodes[idx].1.value_gate
            }
        })
    }

    /// Reads the current live Hebbian fast-weight delta for a connection innovation ID.
    #[inline]
    pub fn conn_fast_weight(&self, id: usize) -> f32 {
        if !self.compiled.ready || !self.plasticity {
            return 0.0;
        }
        for (pidx, &cid) in self.compiled.plastic_conn_ids.iter().enumerate() {
            if cid == id {
                return self.compiled.fast_weights[pidx];
            }
        }
        0.0
    }

    /// Copies live compiled node values, old traces, and gates back into `self.nodes`.
    pub fn sync_nodes(&mut self) {
        if !self.compiled.ready || self.compiled.n_nodes != self.nodes.len() {
            return;
        }
        let n = self.compiled.n_nodes;
        for (idx, (_, node)) in self.nodes.iter_mut().enumerate() {
            node.value = self.compiled.state[idx];
            node.value_old = self.compiled.state[n + idx];
            node.value_gate = self.compiled.values_gate[idx];
        }
    }

    #[inline]
    pub fn get_connection(&self, id: usize) -> Option<&Connection> {
        self.connections
            .binary_search_by_key(&id, |(k, _)| *k)
            .ok()
            .map(|idx| &self.connections[idx].1)
    }

    #[inline]
    pub fn get_connection_mut(&mut self, id: usize) -> Option<&mut Connection> {
        self.connections
            .binary_search_by_key(&id, |(k, _)| *k)
            .ok()
            .map(|idx| &mut self.connections[idx].1)
    }

    #[inline]
    fn insert_node_sorted(&mut self, key: NodeKey, node: Node) {
        match self.nodes.binary_search_by_key(&key, |(k, _)| *k) {
            Ok(idx) => self.nodes[idx].1 = node,
            Err(idx) => self.nodes.insert(idx, (key, node)),
        }
    }

    #[inline]
    fn remove_node_sorted(&mut self, key: &NodeKey) -> Option<Node> {
        match self.nodes.binary_search_by_key(key, |(k, _)| *k) {
            Ok(idx) => Some(self.nodes.remove(idx).1),
            Err(_) => None,
        }
    }

    #[inline]
    fn insert_conn_sorted(&mut self, id: usize, conn: Connection) -> Option<Connection> {
        match self.connections.binary_search_by_key(&id, |(k, _)| *k) {
            Ok(idx) => Some(std::mem::replace(&mut self.connections[idx].1, conn)),
            Err(idx) => {
                self.connections.insert(idx, (id, conn));
                None
            }
        }
    }

    #[inline]
    fn remove_conn_sorted(&mut self, id: usize) -> Option<Connection> {
        match self.connections.binary_search_by_key(&id, |(k, _)| *k) {
            Ok(idx) => Some(self.connections.remove(idx).1),
            Err(_) => None,
        }
    }

    /// Adds input node, returns false if there is no space left.
    pub fn add_input(&mut self) -> bool {
        if self.size_free.0 < 1 {
            return false;
        }
        let k = NodeKey::new(self.size.0, 0);
        self.insert_node_sorted(k, Node::new(Genre::Input, &ActFunc::None));
        self.size_free.0 -= 1;
        self.size.0 += 1;
        self.compiled.ready = false;
        true
    }

    /// Adds output node, returns false if there is no space left.
    pub fn add_output(&mut self, func: &ActFunc) -> bool {
        if self.size_free.1 < 1 {
            return false;
        }
        let k = NodeKey::new(self.size.0 + self.size_free.0 + self.size.1, 0);
        self.insert_node_sorted(k, Node::new(Genre::Output, func));
        self.size_free.1 -= 1;
        self.size.1 += 1;
        self.outputs.push(0.0);
        self.compiled.ready = false;
        true
    }

    /// Expands network I/O dimensions and reserved free space losslessly, remapping existing
    /// output keys and any colliding hidden node keys so all evolved circuits stay intact.
    pub fn expand_io(
        &mut self,
        target_inputs: usize,
        target_outputs: usize,
        free_space: (usize, usize),
        out_func: &ActFunc,
    ) {
        let want_in = target_inputs + 1; // includes bias node 0
        let final_in = self.size.0.max(want_in);
        let final_out = self.size.1.max(target_outputs);
        let final_free = (
            self.size_free.0.max(free_space.0),
            self.size_free.1.max(free_space.1),
        );
        if (final_in, final_out) == self.size && final_free == self.size_free {
            return;
        }

        let old_out_start = self.size.0 + self.size_free.0;
        let new_out_start = final_in + final_free.0;
        let io_ceiling = new_out_start + final_out + final_free.1;

        let mut next_safe = self
            .nodes
            .iter()
            .map(|(k, _)| k.sconn)
            .max()
            .unwrap_or(0)
            .max(io_ceiling)
            + 16;

        let mut remap: std::collections::HashMap<NodeKey, NodeKey> =
            std::collections::HashMap::new();
        for &(k, ref node) in &self.nodes {
            if node.genre == Genre::Output
                && k.sconn >= old_out_start
                && k.sconn < old_out_start + self.size.1
                && new_out_start != old_out_start
            {
                remap.insert(
                    k,
                    NodeKey::new(new_out_start + (k.sconn - old_out_start), k.dup),
                );
            } else if node.genre == Genre::Hidden && k.sconn < io_ceiling {
                remap.insert(k, NodeKey::new(next_safe, k.dup));
                next_safe += 1;
            }
        }

        if !remap.is_empty() {
            let map_k = |k: NodeKey| -> NodeKey { remap.get(&k).copied().unwrap_or(k) };
            for (k, node) in &mut self.nodes {
                *k = map_k(*k);
                node.mem_gater = node.mem_gater.map(map_k);
            }
            for (_, c) in &mut self.connections {
                c.from = map_k(c.from);
                c.to = map_k(c.to);
                c.gater = c.gater.map(map_k);
                c.modulator = c.modulator.map(map_k);
            }
            for layer in &mut self.layer_order {
                for k in layer {
                    *k = map_k(*k);
                }
            }
            for k in &mut self.idle {
                *k = map_k(*k);
            }
        }

        self.nodes.sort_by_key(|(k, _)| *k);
        for i in self.size.0..final_in {
            self.insert_node_sorted(NodeKey::new(i, 0), Node::new(Genre::Input, &ActFunc::None));
        }
        for i in self.size.1..final_out {
            self.insert_node_sorted(
                NodeKey::new(new_out_start + i, 0),
                Node::new(Genre::Output, out_func),
            );
        }

        self.size = (final_in, final_out);
        self.size_free = final_free;
        self.outputs.resize(final_out, 0.0);
        self.sort_layers();
        self.compile();
    }

    /// Zeros vestigial Hebbian plasticity below `PLASTICITY_EPS` and clears its modulator.
    pub fn scrub_micro_plasticity(&mut self) {
        for (_, c) in &mut self.connections {
            if c.plasticity.abs() < PLASTICITY_EPS {
                c.plasticity = 0.0;
                c.modulator = None;
            }
        }
    }

    /// Returns `(hidden_nodes, active_eval_conns)` in O(1) when compiled.
    #[inline]
    pub fn complexity_counts(&self) -> (usize, usize) {
        let hidden = self.nodes.len().saturating_sub(self.size.0 + self.size.1);
        let conns = if self.compiled.ready {
            self.compiled.eval_conns.len()
        } else {
            self.connections.iter().filter(|(_, c)| c.active).count()
        };
        (hidden, conns)
    }

    /// Collects topology and memory/plasticity counts for inspection UIs and diagnostics.
    pub fn topology_stats(&self) -> TopologyStats {
        let mut s = TopologyStats {
            total_nodes: self.nodes.len(),
            hidden_nodes: self.nodes.len().saturating_sub(self.size.0 + self.size.1),
            ..Default::default()
        };
        for (_, n) in &self.nodes {
            if n.genre != Genre::Input && n.alpha < 0.99 {
                s.leaky_nodes += 1;
            }
            if n.mem_gater.is_some() {
                s.latch_nodes += 1;
            }
        }
        for (_, c) in &self.connections {
            if !c.active {
                s.disabled_conns += 1;
                continue;
            }
            s.active_conns += 1;
            if c.plasticity.abs() >= PLASTICITY_EPS {
                s.plastic_conns += 1;
                if c.modulator.is_some() {
                    s.modulated_conns += 1;
                }
            }
            if c.recurrent {
                s.recurrent_conns += 1;
            }
            if c.gater.is_some() {
                s.gated_conns += 1;
            }
        }
        s
    }

    /// Lossless / near-lossless structural optimizer with no ceiling on network growth.
    /// Removes micro-plasticity noise, disabled fossils, tiny non-plastic synapses,
    /// unreachable or dead-end branches, and pure linear `Identity` relay nodes.
    /// Returns `Some(connection)` if a bypass edge was inserted with temporary ID `usize::MAX`.
    pub fn optimize_structure(&mut self, weight_eps: f32) -> Option<Connection> {
        let mut changed = false;
        let rec_enabled = self.recurrence.0;
        let plast_enabled = self.plasticity;

        // 1. Scrub micro-plasticity noise
        for (_, c) in &mut self.connections {
            if c.plasticity.abs() > 0.0 && c.plasticity.abs() < PLASTICITY_EPS {
                c.plasticity = 0.0;
                c.modulator = None;
                changed = true;
            } else if c.plasticity.abs() < PLASTICITY_EPS && c.modulator.is_some() {
                c.modulator = None;
                changed = true;
            }
        }

        // 2. Drop disabled fossils and near-zero non-plastic edges
        let before_conns = self.connections.len();
        self.connections.retain(|(_, c)| {
            c.active
                && (c.plasticity.abs() >= PLASTICITY_EPS || c.weight.abs() >= weight_eps)
        });
        if self.connections.len() != before_conns {
            changed = true;
        }

        // 3. Forward reachability from Input/Bias nodes + backward usefulness from Output nodes
        let n = self.nodes.len();
        if n > 0 {
            let mut outgoing: Vec<Vec<usize>> = vec![Vec::new(); n];
            let mut incoming: Vec<Vec<usize>> = vec![Vec::new(); n];
            for (ci, (_, c)) in self.connections.iter().enumerate() {
                if c.recurrent && !rec_enabled {
                    continue;
                }
                if let (Some(fi), Some(ti)) = (self.node_index(&c.from), self.node_index(&c.to)) {
                    outgoing[fi].push(ci);
                    incoming[ti].push(ci);
                }
            }

            let mut fwd = vec![false; n];
            let mut stack = Vec::new();
            for (idx, (_, node)) in self.nodes.iter().enumerate() {
                if node.genre == Genre::Input {
                    fwd[idx] = true;
                    stack.push(idx);
                }
            }
            while let Some(u) = stack.pop() {
                for &ci in &outgoing[u] {
                    if let Some(ti) = self.node_index(&self.connections[ci].1.to)
                        && !fwd[ti]
                    {
                        fwd[ti] = true;
                        stack.push(ti);
                    }
                }
            }

            let mut bwd = vec![false; n];
            let mut conn_useful = vec![false; self.connections.len()];
            stack.clear();
            for (idx, (_, node)) in self.nodes.iter().enumerate() {
                if node.genre == Genre::Output {
                    bwd[idx] = true;
                    stack.push(idx);
                }
            }
            while let Some(u) = stack.pop() {
                if rec_enabled
                    && let Some(mg) = self.nodes[u].1.mem_gater
                    && let Some(mi) = self.node_index(&mg)
                    && !bwd[mi]
                {
                    bwd[mi] = true;
                    stack.push(mi);
                }
                for &ci in &incoming[u] {
                    let c = &self.connections[ci].1;
                    let Some(fi) = self.node_index(&c.from) else {
                        continue;
                    };
                    if !fwd[fi] {
                        continue;
                    }
                    conn_useful[ci] = true;
                    if !bwd[fi] {
                        bwd[fi] = true;
                        stack.push(fi);
                    }
                    if let Some(gk) = c.gater
                        && let Some(gi) = self.node_index(&gk)
                        && !bwd[gi]
                    {
                        bwd[gi] = true;
                        stack.push(gi);
                    }
                    if plast_enabled
                        && c.plasticity.abs() >= PLASTICITY_EPS
                        && let Some(mk) = c.modulator
                        && let Some(mi) = self.node_index(&mk)
                        && !bwd[mi]
                    {
                        bwd[mi] = true;
                        stack.push(mi);
                    }
                }
            }

            let mut keep_node = vec![false; n];
            for (idx, (_, node)) in self.nodes.iter().enumerate() {
                keep_node[idx] = node.genre != Genre::Hidden || (fwd[idx] && bwd[idx]);
            }

            let mut ci = 0usize;
            self.connections.retain(|_| {
                let k = conn_useful[ci];
                ci += 1;
                k
            });
            if self.connections.len() != conn_useful.len() {
                changed = true;
            }

            let mut ni = 0usize;
            let mut removed_any_node = false;
            self.nodes.retain(|_| {
                let k = keep_node[ni];
                if !k {
                    removed_any_node = true;
                }
                ni += 1;
                k
            });
            if removed_any_node {
                changed = true;
                self.scrub_dangling_node_refs();
            }
        }

        // 4. Collapse pure linear Identity relay nodes
        let mut out_replacement: Option<Connection> = None;
        loop {
            let mut collapsed = false;
            let candidate = self.find_relay_candidate(true);
            let Some((h_key, in_id, out_id)) = candidate else {
                break;
            };
            let Some(c_in) = self.get_connection(in_id).cloned() else {
                break;
            };
            let Some(c_out) = self.get_connection(out_id).cloned() else {
                break;
            };
            let eff_w = (c_in.weight * c_out.weight).clamp(-9.9, 9.9);
            if let Some((_, existing)) = self.connections.iter_mut().find(|(_, c)| {
                c.active
                    && c.from == c_in.from
                    && c.to == c_out.to
                    && !c.recurrent
                    && c.gater.is_none()
                    && c.plasticity.abs() < PLASTICITY_EPS
            }) {
                existing.assign_weight(existing.weight + eff_w);
                self.remove_node_sorted(&h_key);
                self.connections
                    .retain(|(id, c)| *id != in_id && *id != out_id && c.from != h_key && c.to != h_key);
                changed = true;
                collapsed = true;
            } else if !self.connections.iter().any(|(_, c)| {
                c.from == c_in.from && c.to == c_out.to && !c.recurrent
            }) {
                self.remove_node_sorted(&h_key);
                self.connections
                    .retain(|(id, c)| *id != in_id && *id != out_id && c.from != h_key && c.to != h_key);
                let mut replacement = Connection::new(c_in.from, c_out.to, false);
                replacement.assign_weight(eff_w);
                self.insert_conn_sorted(usize::MAX, replacement.clone());
                out_replacement = Some(replacement);
                changed = true;
                break;
            }
            if !collapsed {
                break;
            }
        }

        if changed {
            self.sort_layers();
        }
        out_replacement
    }

    fn scrub_dangling_node_refs(&mut self) {
        let valid_keys: Vec<NodeKey> = self.nodes.iter().map(|(k, _)| *k).collect();
        let exists = |k: NodeKey| valid_keys.binary_search(&k).is_ok();
        for (_, c) in &mut self.connections {
            if let Some(g) = c.gater
                && !exists(g)
            {
                c.gater = None;
            }
            if let Some(m) = c.modulator
                && !exists(m)
            {
                c.modulator = None;
            }
        }
        for (_, n) in &mut self.nodes {
            if let Some(mg) = n.mem_gater
                && !exists(mg)
            {
                n.mem_gater = None;
            }
        }
    }

    fn find_relay_candidate(&self, strict_identity: bool) -> Option<(NodeKey, usize, usize)> {
        let n = self.nodes.len();
        let mut in_edges: Vec<Vec<(usize, &Connection)>> = vec![Vec::new(); n];
        let mut out_edges: Vec<Vec<(usize, &Connection)>> = vec![Vec::new(); n];
        let mut is_ctrl_ref = vec![false; n];

        for (_, node) in &self.nodes {
            if let Some(mg) = node.mem_gater
                && let Some(mi) = self.node_index(&mg)
            {
                is_ctrl_ref[mi] = true;
            }
        }
        for &(id, ref c) in &self.connections {
            if let Some(gk) = c.gater
                && let Some(gi) = self.node_index(&gk)
            {
                is_ctrl_ref[gi] = true;
            }
            if let Some(mk) = c.modulator
                && let Some(mi) = self.node_index(&mk)
            {
                is_ctrl_ref[mi] = true;
            }
            if !c.active || c.from == c.to {
                continue;
            }
            if let (Some(fi), Some(ti)) = (self.node_index(&c.from), self.node_index(&c.to)) {
                out_edges[fi].push((id, c));
                in_edges[ti].push((id, c));
            }
        }

        let rec_enabled = self.recurrence.0;
        for (idx, &(h_key, ref node)) in self.nodes.iter().enumerate() {
            if node.genre != Genre::Hidden || is_ctrl_ref[idx] {
                continue;
            }
            if in_edges[idx].len() != 1 || out_edges[idx].len() != 1 {
                continue;
            }
            let (in_id, c_in) = in_edges[idx][0];
            let (out_id, c_out) = out_edges[idx][0];
            if c_in.from == c_out.to {
                continue;
            }
            if strict_identity {
                if node.act_func != ActFunc::Identity {
                    continue;
                }
                if rec_enabled && (node.alpha < 0.98 || node.mem_gater.is_some()) {
                    continue;
                }
                if c_in.recurrent
                    || c_out.recurrent
                    || c_in.gater.is_some()
                    || c_out.gater.is_some()
                    || c_in.plasticity.abs() >= PLASTICITY_EPS
                    || c_out.plasticity.abs() >= PLASTICITY_EPS
                {
                    continue;
                }
                if self.ff_reaches_without(c_out.to, c_in.from, h_key) {
                    continue;
                }
            } else {
                if node.alpha < 0.82 || node.mem_gater.is_some() {
                    continue;
                }
                if c_in.recurrent && c_out.recurrent {
                    continue;
                }
                let is_rec = c_in.recurrent || c_out.recurrent;
                if !is_rec && self.ff_reaches_without(c_out.to, c_in.from, h_key) {
                    continue;
                }
                if c_in.gater.is_some()
                    || c_out.gater.is_some()
                    || c_in.plasticity.abs() >= PLASTICITY_EPS
                    || c_out.plasticity.abs() >= PLASTICITY_EPS
                {
                    continue;
                }
            }
            return Some((h_key, in_id, out_id));
        }
        None
    }

    /// Organic continuous optimization step: always removes dead/fossil/linear-relay bloat,
    /// and with probability `prob` trims one weak redundant edge or collapses one memoryless relay.
    pub fn auto_prune_step(&mut self, prob: f32) -> Option<Connection> {
        let opt = self.optimize_structure(0.015);
        if opt.is_some() {
            return opt;
        }
        let mut rng = rand::rng();
        if !rng.random_bool(prob.clamp(0.0, 1.0) as f64) {
            return None;
        }

        // 1. Prefer removing one weak redundant non-plastic edge
        let n = self.nodes.len();
        let mut in_deg = vec![0usize; n];
        let mut out_deg = vec![0usize; n];
        for (_, c) in &self.connections {
            if c.active && c.from != c.to {
                if let (Some(fi), Some(ti)) = (self.node_index(&c.from), self.node_index(&c.to)) {
                    out_deg[fi] += 1;
                    in_deg[ti] += 1;
                }
            }
        }

        let weak_edge = self
            .connections
            .iter()
            .filter(|(_, c)| {
                c.active
                    && c.plasticity.abs() < PLASTICITY_EPS
                    && c.weight.abs() < 0.18
                    && c.from != c.to
                    && self.node_index(&c.to).is_some_and(|ti| in_deg[ti] >= 2)
                    && self
                        .node_index(&c.from)
                        .is_some_and(|fi| self.nodes[fi].1.genre == Genre::Input || out_deg[fi] >= 2)
            })
            .map(|(id, _)| *id)
            .choose(&mut rng);

        if let Some(id) = weak_edge {
            self.remove_conn_sorted(id);
            self.sort_layers();
            return None;
        }

        // 2. Otherwise collapse one memoryless 1-in, 1-out hidden relay
        if let Some((h_key, in_id, out_id)) = self.find_relay_candidate(false)
            && let (Some(c_in), Some(c_out)) = (
                self.get_connection(in_id).cloned(),
                self.get_connection(out_id).cloned(),
            )
        {
            let is_rec = c_in.recurrent || c_out.recurrent;
            let eff_w = (c_in.weight * c_out.weight).clamp(-6.0, 6.0);
            if let Some((_, existing)) = self.connections.iter_mut().find(|(_, c)| {
                c.active
                    && c.from == c_in.from
                    && c.to == c_out.to
                    && c.recurrent == is_rec
                    && c.gater.is_none()
                    && c.plasticity.abs() < PLASTICITY_EPS
            }) {
                existing.assign_weight((existing.weight + eff_w).clamp(-9.9, 9.9));
                self.remove_node_sorted(&h_key);
                self.connections
                    .retain(|(id, c)| *id != in_id && *id != out_id && c.from != h_key && c.to != h_key);
                self.sort_layers();
                return None;
            } else if !self.connections.iter().any(|(_, c)| {
                c.from == c_in.from && c.to == c_out.to && c.recurrent == is_rec
            }) {
                self.remove_node_sorted(&h_key);
                self.connections
                    .retain(|(id, c)| *id != in_id && *id != out_id && c.from != h_key && c.to != h_key);
                let mut replacement = Connection::new(c_in.from, c_out.to, is_rec);
                replacement.assign_weight(eff_w);
                self.insert_conn_sorted(usize::MAX, replacement.clone());
                self.sort_layers();
                return Some(replacement);
            }
        }
        None
    }

    /// Cleans up network by removing inactive/zero-weight edges and merging identical connections.
    pub fn post_process(&mut self) {
        self.connections
            .retain(|(_, c)| c.active && c.weight.abs() > 0.0001);

        let mut merged: Vec<(usize, Connection)> = Vec::with_capacity(self.connections.len());
        for (id, c) in self.connections.drain(..) {
            if let Some((_, existing)) = merged.iter_mut().find(|(_, ec)| {
                ec.from == c.from
                    && ec.to == c.to
                    && ec.gater == c.gater
                    && ec.recurrent == c.recurrent
                    && ec.modulator == c.modulator
                    && ec.plasticity == 0.0
                    && c.plasticity == 0.0
            }) {
                existing.assign_weight(existing.weight + c.weight);
            } else {
                merged.push((id, c));
            }
        }
        self.connections = merged;
        self.sort_layers();
    }

    /// Compares self with other network, higher return means other is more different.
    /// - `c1` - excess genes weight,
    /// - `c2` - disjoint genes weight,
    /// - `c3` - weight / gate / plasticity difference between matching genes,
    /// - `c4` - different activation / timescale / mem_gater in matching nodes weight.
    pub fn compare(&self, nn: &NN, c1: f32, c2: f32, c3: f32, c4: f32) -> f32 {
        let a_conns = &self.connections;
        let b_conns = &nn.connections;

        let max_a = a_conns
            .iter()
            .rev()
            .find(|(k, _)| *k < usize::MAX - 1)
            .map(|(k, _)| *k);
        let max_b = b_conns
            .iter()
            .rev()
            .find(|(k, _)| *k < usize::MAX - 1)
            .map(|(k, _)| *k);

        let (excess, disjoint, weight) = match (max_a, max_b) {
            (None, None) => (0.0, 0.0, 0.0),
            (Some(_), None) => (c1, 0.0, 0.0),
            (None, Some(_)) => (c1, 0.0, 0.0),
            (Some(ma), Some(mb)) => {
                let min_max = ma.min(mb);
                let mut g_e = 0usize;
                let mut g_d = 0usize;
                let mut g_wd = 0.0f32;
                let mut g_m = 0usize;

                let mut ia = 0usize;
                let mut ib = 0usize;
                while ia < a_conns.len() && ib < b_conns.len() {
                    let (ka, ca) = &a_conns[ia];
                    if *ka >= usize::MAX - 1 {
                        ia += 1;
                        continue;
                    }
                    let (kb, cb) = &b_conns[ib];
                    if *kb >= usize::MAX - 1 {
                        ib += 1;
                        continue;
                    }
                    if ka == kb {
                        g_m += 1;
                        let pa = if ca.plasticity.abs() >= PLASTICITY_EPS { ca.plasticity } else { 0.0 };
                        let pb = if cb.plasticity.abs() >= PLASTICITY_EPS { cb.plasticity } else { 0.0 };
                        g_wd += (ca.weight - cb.weight).abs()
                            + 0.5 * (pa - pb).abs()
                            + if ca.gater != cb.gater { 0.2 } else { 0.0 }
                            + if ca.modulator != cb.modulator { 0.2 } else { 0.0 };
                        ia += 1;
                        ib += 1;
                    } else if ka < kb {
                        if *ka > min_max {
                            g_e += 1;
                        } else {
                            g_d += 1;
                        }
                        ia += 1;
                    } else {
                        if *kb > min_max {
                            g_e += 1;
                        } else {
                            g_d += 1;
                        }
                        ib += 1;
                    }
                }
                while ia < a_conns.len() {
                    let ka = a_conns[ia].0;
                    if ka < usize::MAX - 1 {
                        if ka > min_max {
                            g_e += 1;
                        } else {
                            g_d += 1;
                        }
                    }
                    ia += 1;
                }
                while ib < b_conns.len() {
                    let kb = b_conns[ib].0;
                    if kb < usize::MAX - 1 {
                        if kb > min_max {
                            g_e += 1;
                        } else {
                            g_d += 1;
                        }
                    }
                    ib += 1;
                }

                let amount = a_conns.len().max(b_conns.len()).max(1) as f32;
                let excess = (c1 * (g_e as f32)) / amount;
                let disjoint = (c2 * (g_d as f32)) / amount;
                let weight = if g_m != 0 {
                    c3 * (g_wd / (g_m as f32))
                } else {
                    0.0
                };
                (excess, disjoint, weight)
            }
        };

        // Node structural/parameter comparison (O(|V_a| + |V_b|) two-pointer merge)
        let mut node_diff = 0.0f32;
        let mut ia = 0usize;
        let mut ib = 0usize;
        while ia < self.nodes.len() && ib < nn.nodes.len() {
            let (ka, na) = &self.nodes[ia];
            let (kb, nb) = &nn.nodes[ib];
            if ka == kb {
                if na.act_func != nb.act_func {
                    node_diff += 1.0;
                }
                if (na.alpha - nb.alpha).abs() > 1e-4 {
                    node_diff += ((na.alpha.ln() - nb.alpha.ln()).abs() / 6.91).min(1.0);
                }
                if na.mem_gater != nb.mem_gater {
                    node_diff += 0.5;
                }
                ia += 1;
                ib += 1;
            } else if ka < kb {
                ia += 1;
            } else {
                ib += 1;
            }
        }
        let nodes_max = self.nodes.len().max(nn.nodes.len()).max(1) as f32;
        let node_term = (node_diff / nodes_max) * c4;

        excess + disjoint + weight + node_term
    }

    /// Clones network with higher fitness, averages matching genes, and resets runtime state.
    pub fn crossover(&self, nn: &NN) -> NN {
        let (fitter, other) = if self.fitness >= nn.fitness {
            (self, nn)
        } else {
            (nn, self)
        };
        let mut child = fitter.clone();
        child.elite_shield = false;

        // Average matching connections in O(|E_a| + |E_b|)
        let mut ic = 0usize;
        let mut io = 0usize;
        while ic < child.connections.len() && io < other.connections.len() {
            let kc = child.connections[ic].0;
            let ko = other.connections[io].0;
            if kc == ko {
                let cc = &mut child.connections[ic].1;
                let co = &other.connections[io].1;
                cc.weight = 0.5 * (cc.weight + co.weight);
                let cp = cc.plasticity.abs() >= PLASTICITY_EPS;
                let op = co.plasticity.abs() >= PLASTICITY_EPS;
                if cp && op {
                    let avg_p = 0.5 * (cc.plasticity + co.plasticity);
                    if avg_p.abs() >= PLASTICITY_EPS {
                        cc.plasticity = avg_p;
                        cc.plasticity_decay = (cc.plasticity_decay * co.plasticity_decay)
                            .sqrt()
                            .clamp(0.0005, 0.2);
                    } else {
                        cc.plasticity = 0.0;
                        cc.modulator = None;
                    }
                } else if !cp {
                    cc.plasticity = 0.0;
                    cc.modulator = None;
                }
                ic += 1;
                io += 1;
            } else if kc < ko {
                ic += 1;
            } else {
                io += 1;
            }
        }

        // Geometric-mean matching non-input node alphas in O(|V_a| + |V_b|)
        let mut ic = 0usize;
        let mut io = 0usize;
        while ic < child.nodes.len() && io < other.nodes.len() {
            let kc = child.nodes[ic].0;
            let ko = other.nodes[io].0;
            if kc == ko {
                let nc = &mut child.nodes[ic].1;
                let no = &other.nodes[io].1;
                if nc.genre != Genre::Input {
                    nc.alpha = (nc.alpha * no.alpha).sqrt().clamp(0.001, 1.0);
                }
                ic += 1;
                io += 1;
            } else if kc < ko {
                ic += 1;
            } else {
                io += 1;
            }
        }

        child.reset_state();
        child.compile();
        child
    }

    /// Resets all node activations, memory traces, gates, outputs, and fast-weights to zero.
    pub fn reset_state(&mut self) {
        for (_, n) in &mut self.nodes {
            n.value = 0.0;
            n.value_gate = 0.0;
            n.value_old = 0.0;
        }
        self.outputs.fill(0.0);
        self.compiled.state.fill(0.0);
        self.compiled.values_gate.fill(0.0);
        if let Some(last) = self.compiled.values_gate.last_mut() {
            *last = 1.0;
        }
        self.compiled.fast_weights.fill(0.0);
    }

    /// Compiles `nodes`, `connections`, and `layer_order` into a flat zero-allocation schedule.
    pub fn compile(&mut self) {
        // Preserve existing state by NodeKey if compiled buffers had prior runtime data
        let prev_n = self.compiled.n_nodes;
        let prev_keys = std::mem::take(&mut self.compiled.node_keys);
        let prev_state = std::mem::take(&mut self.compiled.state);
        let prev_gates = std::mem::take(&mut self.compiled.values_gate);
        let has_prev = !prev_keys.is_empty()
            && prev_keys.len() == prev_n
            && prev_state.len() == prev_n * 2
            && prev_gates.len() >= prev_n;

        let n_nodes = self.nodes.len();
        let no_gate_idx = n_nodes as u32;
        let mut node_keys = Vec::with_capacity(n_nodes);
        let mut state = vec![0.0f32; n_nodes * 2];
        let mut values_gate = Vec::with_capacity(n_nodes + 1);

        let mut p_idx = 0usize;
        for (idx, (k, n)) in self.nodes.iter().enumerate() {
            node_keys.push(*k);
            let mut v = n.value;
            let mut vo = n.value_old;
            let mut vg = n.value_gate;
            if has_prev {
                while p_idx < prev_keys.len() && prev_keys[p_idx] < *k {
                    p_idx += 1;
                }
                if p_idx < prev_keys.len() && prev_keys[p_idx] == *k {
                    v = prev_state[p_idx];
                    vo = prev_state[prev_n + p_idx];
                    vg = prev_gates[p_idx];
                }
            }
            state[idx] = v;
            state[n_nodes + idx] = vo;
            values_gate.push(vg);
        }
        values_gate.push(1.0); // sentinel at no_gate_idx

        let bias_idx = self
            .node_index(&NodeKey::new(0, 0))
            .expect("Bias node missing") as u32;

        let mut input_indices = Vec::with_capacity(self.size.0.saturating_sub(1));
        for i in 1..self.size.0 {
            if let Some(idx) = self.node_index(&NodeKey::new(i, 0)) {
                input_indices.push(idx as u32);
            }
        }

        let mut output_indices = Vec::with_capacity(self.size.1);
        let out_start = self.size.0 + self.size_free.0;
        for i in 0..self.size.1 {
            if let Some(idx) = self.node_index(&NodeKey::new(out_start + i, 0)) {
                output_indices.push(idx as u32);
            }
        }
        if self.outputs.len() != output_indices.len() {
            self.outputs.resize(output_indices.len(), 0.0);
        }

        // Group active connections by destination node index
        let mut incoming: Vec<Vec<(usize, &Connection)>> = vec![Vec::new(); n_nodes];
        let rec_enabled = self.recurrence.0;
        for &(id, ref c) in &self.connections {
            if !c.active {
                continue;
            }
            if c.recurrent && !rec_enabled {
                continue;
            }
            if let Some(to_idx) = self.node_index(&c.to) {
                incoming[to_idx].push((id, c));
            }
        }

        let mut eval_nodes = Vec::with_capacity(n_nodes);
        let mut eval_conns = Vec::new();
        let mut plastic_conns = Vec::new();
        let mut plastic_conn_ids = Vec::new();
        let mut fast_weights = Vec::new();
        let plast_enabled = self.plasticity;

        for layer in &self.layer_order {
            for key in layer {
                let Some(idx) = self.node_index(key) else {
                    continue;
                };
                let node = &self.nodes[idx].1;
                let inc = &incoming[idx];

                // Skip input/bias nodes unless they actually have incoming modulation edges
                if node.genre == Genre::Input && inc.is_empty() {
                    continue;
                }

                let conn_start = eval_conns.len() as u32;
                for &(cid, c) in inc {
                    let Some(from_idx) = self.node_index(&c.from) else {
                        continue;
                    };
                    let src_idx = if c.recurrent {
                        (n_nodes + from_idx) as u32
                    } else {
                        from_idx as u32
                    };
                    let gater_idx = c
                        .gater
                        .and_then(|gk| self.node_index(&gk))
                        .map(|i| i as u32)
                        .unwrap_or(no_gate_idx);

                    let plastic_idx = if plast_enabled && c.plasticity.abs() >= PLASTICITY_EPS {
                        let pidx = plastic_conns.len() as u32;
                        let mod_idx = c
                            .modulator
                            .and_then(|mk| self.node_index(&mk))
                            .map(|i| i as u32)
                            .unwrap_or(bias_idx);
                        plastic_conns.push(PlasticConn {
                            fast_idx: pidx,
                            src_idx,
                            to_idx: idx as u32,
                            modulator_idx: mod_idx,
                            eta: c.plasticity,
                            decay: c.plasticity_decay,
                        });
                        plastic_conn_ids.push(cid);
                        fast_weights.push(0.0);
                        pidx
                    } else {
                        u32::MAX
                    };

                    eval_conns.push(EvalConn {
                        src_idx,
                        gater_idx,
                        weight: c.weight,
                        plastic_idx,
                    });
                }
                let conn_end = eval_conns.len() as u32;

                let (alpha, mem_gater_idx) = if rec_enabled {
                    let mg = node
                        .mem_gater
                        .and_then(|mk| self.node_index(&mk))
                        .map(|i| i as u32)
                        .unwrap_or(no_gate_idx);
                    (node.alpha.clamp(0.001, 1.0), mg)
                } else {
                    (1.0, no_gate_idx)
                };

                eval_nodes.push(EvalNode {
                    node_idx: idx as u32,
                    conn_start,
                    conn_end,
                    act_func: node.act_func,
                    alpha,
                    mem_gater_idx,
                });
            }
        }

        self.compiled = CompiledNet {
            ready: true,
            n_nodes,
            node_keys,
            bias_idx,
            input_indices,
            output_indices,
            state,
            values_gate,
            fast_weights,
            plastic_conn_ids,
            eval_nodes,
            eval_conns,
            plastic_conns,
        };
    }

    /// Calculates every node output according to compiled layer ordering with zero heap allocations.
    #[inline]
    pub fn process_network(&mut self, inputs: &[f32]) -> &Vec<f32> {
        if !self.compiled.ready {
            self.compile();
        }

        let c = &mut self.compiled;
        let n_nodes = c.n_nodes;
        {
            // Snapshot previous tick outputs [0..n_nodes] -> [n_nodes..2*n_nodes]
            let (vals, olds) = c.state.split_at_mut(n_nodes);
            olds.copy_from_slice(vals);
        }

        let bias = c.bias_idx as usize;
        c.state[bias] = 1.0;
        c.state[n_nodes + bias] = 1.0;
        c.values_gate[bias] = 0.7;

        let r = self.recurrence.1.clamp(0.0, 1.0);
        let one_minus_r = 1.0 - r;
        for (i, &in_idx_u32) in c.input_indices.iter().enumerate() {
            let idx = in_idx_u32 as usize;
            let raw = inputs.get(i).copied().unwrap_or(0.0);
            let x = if raw.is_finite() { raw } else { 0.0 };
            c.state[n_nodes + idx] = c.state[n_nodes + idx] * one_minus_r + x * r;
            c.state[idx] = x;
            c.values_gate[idx] = (0.2 * x + 0.5).clamp(0.0, 1.0);
        }

        let eval_nodes = &c.eval_nodes;
        let eval_conns = &c.eval_conns;
        let state = &mut c.state;
        let values_gate = &mut c.values_gate;

        if !self.plasticity || c.plastic_conns.is_empty() {
            for en in eval_nodes {
                let mut sum = 0.0f32;
                let start = en.conn_start as usize;
                let end = en.conn_end as usize;
                for ec in &eval_conns[start..end] {
                    sum += state[ec.src_idx as usize]
                        * ec.weight
                        * values_gate[ec.gater_idx as usize];
                }

                let nidx = en.node_idx as usize;
                let prev = state[nidx];
                let cand = en.act_func.run(sum, prev);

                if en.act_func == ActFunc::None {
                    let new_val = cand.clamp(-100.0, 100.0);
                    state[nidx] = new_val;
                    values_gate[nidx] = (0.2 * new_val + 0.5).clamp(0.0, 1.0);
                } else {
                    let z = en.alpha * values_gate[en.mem_gater_idx as usize];
                    let new_val = (prev + z * (cand - prev)).clamp(-100.0, 100.0);
                    state[nidx] = new_val;
                    values_gate[nidx] = (0.2 * sum + 0.5).clamp(0.0, 1.0);
                }
            }
        } else {
            let fast_weights = &mut c.fast_weights;
            for en in eval_nodes {
                let mut sum = 0.0f32;
                let start = en.conn_start as usize;
                let end = en.conn_end as usize;
                for ec in &eval_conns[start..end] {
                    let mut w = ec.weight;
                    if ec.plastic_idx != u32::MAX {
                        w += fast_weights[ec.plastic_idx as usize];
                    }
                    sum += state[ec.src_idx as usize] * w * values_gate[ec.gater_idx as usize];
                }

                let nidx = en.node_idx as usize;
                let prev = state[nidx];
                let cand = en.act_func.run(sum, prev);

                if en.act_func == ActFunc::None {
                    let new_val = cand.clamp(-100.0, 100.0);
                    state[nidx] = new_val;
                    values_gate[nidx] = (0.2 * new_val + 0.5).clamp(0.0, 1.0);
                } else {
                    let z = en.alpha * values_gate[en.mem_gater_idx as usize];
                    let new_val = (prev + z * (cand - prev)).clamp(-100.0, 100.0);
                    state[nidx] = new_val;
                    values_gate[nidx] = (0.2 * sum + 0.5).clamp(0.0, 1.0);
                }
            }

            // Neuromodulated Hebbian fast-weight update (branchless via src_idx and bias_idx sentinel)
            for pc in &c.plastic_conns {
                let pre_raw = state[pc.src_idx as usize];
                let post_raw = state[pc.to_idx as usize];
                let pre = pre_raw / (1.0 + pre_raw.abs());
                let post = post_raw / (1.0 + post_raw.abs());
                let m = state[pc.modulator_idx as usize].clamp(-1.0, 1.0);
                let fw = &mut fast_weights[pc.fast_idx as usize];
                *fw = (*fw * (1.0 - pc.decay) + pc.eta * m * pre * post).clamp(-5.0, 5.0);
            }
        }

        for (out_slot, &oidx) in self.outputs.iter_mut().zip(c.output_indices.iter()) {
            *out_slot = state[oidx as usize];
        }
        &self.outputs
    }

    /// Convenience slice wrapper around `process_network`.
    #[inline]
    pub fn process_slice(&mut self, inputs: &[f32]) -> &[f32] {
        self.process_network(inputs).as_slice()
    }

    /// Mutates network according to chances (or prunes if pruning is enabled).
    /// Returns `Some(new_connection)` and/or `Some((in_conn, out_conn))` from node split.
    /// NEAT handler assigns global innovation IDs via `correct_keys`.
    pub fn mutate(&mut self) -> (Option<Connection>, Option<(Connection, Connection)>) {
        if self.elite_shield {
            self.elite_shield = false;
            return (None, None);
        }

        self.generation += 1;

        let mut n_conn = None;
        let mut n_node = None;
        let mut structural = false;

        let mut rng = rand::rng();
        let do_prune = self.pruning.0
            && rng.random_bool(self.pruning.1.clamp(0.15, 0.85) as f64);

        if !do_prune {
            let mut weights = self.chances;
            if !self.recurrence.0 {
                weights[8] = 0;
                weights[9] = 0;
                weights[10] = 0;
            }
            if !self.plasticity {
                weights[11] = 0;
                weights[12] = 0;
            }
            if self.functions_allowed.is_empty() {
                weights[7] = 0;
            }

            if weights.iter().sum::<usize>() == 0 {
                return (None, None);
            }

            let dist = WeightedIndex::new(&weights).unwrap();
            match dist.sample(&mut rng) {
                0 => {
                    self.m_connection_weight();
                    // Fast path: weights changed, topology unchanged
                    self.compiled.ready = false;
                }
                1 => {
                    n_conn = self.m_connection_add();
                    structural = n_conn.is_some();
                }
                2 => {
                    n_node = self.m_node_add();
                    structural = n_node.is_some();
                }
                3 => {
                    self.m_connection_gater_add();
                    self.compiled.ready = false;
                }
                4 => {
                    self.m_connection_gater_remove();
                    self.compiled.ready = false;
                }
                5 => {
                    self.m_connection_enable();
                    structural = true;
                }
                6 => {
                    self.m_connection_disable();
                    structural = true;
                }
                7 => {
                    self.m_node_func();
                    self.compiled.ready = false;
                }
                8 => {
                    self.m_node_alpha();
                    self.compiled.ready = false;
                }
                9 => {
                    self.m_node_mem_gater_add();
                    self.compiled.ready = false;
                }
                10 => {
                    self.m_node_mem_gater_remove();
                    self.compiled.ready = false;
                }
                11 => {
                    self.m_connection_plasticity();
                    self.compiled.ready = false;
                }
                12 => {
                    self.m_connection_modulator();
                    self.compiled.ready = false;
                }
                _ => unreachable!(),
            }
        } else {
            n_conn = self.prune(self.pruning.1 as f64);
            structural = true;
        }

        if structural {
            self.sort_layers();
        }
        (n_conn, n_node)
    }

    /// Deletes nodes or connections in a minimally destructive manner,
    /// and scrubs vestigial micro-plasticity noise.
    fn prune(&mut self, p: f64) -> Option<Connection> {
        let mut rng = rand::rng();
        let mut out: Option<Connection> = None;

        if let Some((_, c)) = self
            .connections
            .iter_mut()
            .filter(|(_, c)| c.plasticity.abs() > 0.0 && c.plasticity.abs() < 0.035)
            .choose(&mut rng)
        {
            c.plasticity = 0.0;
            c.modulator = None;
        }

        let n_nodes = self.nodes.len();
        let mut in_cnt = vec![0usize; n_nodes];
        let mut out_cnt = vec![0usize; n_nodes];
        for (idx, (_, n)) in self.nodes.iter().enumerate() {
            if n.genre == Genre::Input {
                in_cnt[idx] = 1;
            } else if n.genre == Genre::Output {
                out_cnt[idx] = 1;
            }
        }

        for (_, c) in &self.connections {
            if c.active && c.to != c.from {
                if let (Some(ti), Some(fi)) = (self.node_index(&c.to), self.node_index(&c.from)) {
                    in_cnt[ti] += 1;
                    out_cnt[fi] += 1;
                }
            }
        }

        let d_nodes: Vec<NodeKey> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(idx, (_, n))| {
                n.genre == Genre::Hidden && in_cnt[*idx] == 1 && out_cnt[*idx] == 1
            })
            .map(|(_, (k, _))| *k)
            .collect();

        let d_conn: Vec<usize> = self
            .connections
            .iter()
            .filter(|(ori_k, ori_v)| {
                ori_v.to == ori_v.from
                    || (self.connections.iter().any(|(k, v)| {
                        *k != *ori_k && v.to == ori_v.to && v.to != v.from && v.active
                    }) && self.connections.iter().any(|(k, v)| {
                        *k != *ori_k && v.from == ori_v.from && v.to != v.from && v.active
                    }))
            })
            .map(|(k, _)| *k)
            .collect();

        if !d_nodes.is_empty() && rng.random_bool(p.clamp(0.0, 1.0)) {
            let key = *d_nodes.choose(&mut rng).unwrap();
            self.remove_node_sorted(&key);

            let tbd1 = self
                .connections
                .iter()
                .find(|(_, c)| c.to == key && c.to != c.from && c.active)
                .map(|(_, c)| c.clone());
            let tbd2 = tbd1.as_ref().and_then(|t1| {
                self.connections
                    .iter()
                    .find(|(_, c)| c.from == key && c.to != c.from && c.active && *c != *t1)
                    .map(|(_, c)| c.clone())
            });

            self.connections.retain(|(_, c)| c.to != key && c.from != key);

            if let (Some(tbd1), Some(tbd2)) = (tbd1, tbd2) {
                let is_rec = tbd1.recurrent && tbd2.recurrent;
                let bypass_w = (tbd1.weight * tbd2.weight).clamp(-6.0, 6.0);
                if let Some((_, e_conn)) = self.connections.iter_mut().find(|(_, v)| {
                    v.from == tbd1.from && v.to == tbd2.to && v.recurrent == is_rec
                }) {
                    if e_conn.active {
                        e_conn.assign_weight(e_conn.weight + bypass_w);
                    } else {
                        e_conn.active = true;
                        e_conn.assign_weight(bypass_w);
                    }
                } else {
                    let mut replacement = Connection::new(tbd1.from, tbd2.to, is_rec);
                    replacement.assign_weight(bypass_w);
                    out = Some(replacement.clone());
                    self.insert_conn_sorted(usize::MAX, replacement);
                }
            }

            // Scrub dangling references to deleted node
            self.scrub_dangling_node_refs();
        } else if !d_conn.is_empty() {
            let key = *d_conn.choose(&mut rng).unwrap();
            self.remove_conn_sorted(key);
        }
        out
    }

    /// Splits an existing active connection with a new hidden node.
    fn m_node_add(&mut self) -> Option<(Connection, Connection)> {
        let mut rng = rand::rng();
        let c_idx = match self
            .connections
            .iter()
            .enumerate()
            .filter(|(_, (_, c))| c.active)
            .choose(&mut rng)
        {
            Some((idx, _)) => idx,
            None => return None,
        };

        let c_key = self.connections[c_idx].0;
        let dup = self
            .nodes
            .iter()
            .filter(|(k, _)| k.sconn == c_key)
            .map(|(k, _)| k.dup + 1)
            .max()
            .unwrap_or(0);
        let key = NodeKey::new(c_key, dup);

        let act = if !self.functions_allowed.is_empty() {
            ActFunc::random(&self.functions_allowed)
        } else {
            self.function_io
        };
        let new_node = Node::new_with_alpha(Genre::Hidden, &act, 1.0);
        self.insert_node_sorted(key, new_node);

        // Re-locate c_key after node insertion (connections unchanged)
        let c_mut = self.get_connection_mut(c_key).unwrap();
        c_mut.active = false;
        let c = c_mut.clone();

        let mut c_in = Connection::new(c.from, key, c.recurrent);
        c_in.assign_weight(1.0);
        let to_is_input = self
            .get_node(&c.to)
            .map(|n| n.genre == Genre::Input)
            .unwrap_or(false);
        let mut c_out = Connection::new(key, c.to, to_is_input);
        c_out.assign_weight(c.weight);

        self.insert_conn_sorted(usize::MAX, c_in.clone());
        self.insert_conn_sorted(usize::MAX - 1, c_out.clone());
        Some((c_in, c_out))
    }

    /// Returns whether `start_key` can reach `target_key` through active feedforward edges.
    fn ff_reaches(&self, start_key: NodeKey, target_key: NodeKey) -> bool {
        self.ff_reaches_impl(start_key, target_key, None)
    }

    /// Returns whether `start_key` can reach `target_key` through active feedforward edges
    /// without traversing `excluded`.
    fn ff_reaches_without(
        &self,
        start_key: NodeKey,
        target_key: NodeKey,
        excluded: NodeKey,
    ) -> bool {
        if start_key == excluded || target_key == excluded {
            return false;
        }
        self.ff_reaches_impl(start_key, target_key, Some(excluded))
    }

    fn ff_reaches_impl(
        &self,
        start_key: NodeKey,
        target_key: NodeKey,
        excluded: Option<NodeKey>,
    ) -> bool {
        if start_key == target_key {
            return true;
        }
        let n = self.nodes.len();
        let Some(start) = self.node_index(&start_key) else {
            return false;
        };
        let Some(target) = self.node_index(&target_key) else {
            return false;
        };
        let excl_idx = excluded.and_then(|k| self.node_index(&k));

        let mut visited = vec![false; n];
        let mut stack = vec![start];
        visited[start] = true;
        while let Some(cur) = stack.pop() {
            let cur_key = self.nodes[cur].0;
            for (_, c) in &self.connections {
                if c.active && !c.recurrent && c.from == cur_key {
                    if let Some(nxt) = self.node_index(&c.to) {
                        if excl_idx == Some(nxt) {
                            continue;
                        }
                        if nxt == target {
                            return true;
                        }
                        if !visited[nxt] {
                            visited[nxt] = true;
                            stack.push(nxt);
                        }
                    }
                }
            }
        }
        false
    }

    #[inline]
    fn has_connection(&self, from: NodeKey, to: NodeKey, recurrent: bool) -> bool {
        self.connections
            .iter()
            .any(|(_, c)| c.from == from && c.to == to && c.recurrent == recurrent)
    }

    #[inline]
    fn valid_ff_pair(&self, from_key: NodeKey, from_genre: Genre, to_key: NodeKey, to_genre: Genre) -> bool {
        from_key != to_key
            && to_genre != Genre::Input
            && !(from_genre == Genre::Output && to_genre == Genre::Output)
            && !(from_genre == Genre::Output && to_genre == Genre::Input)
            && !self.has_connection(from_key, to_key, false)
            && !self.ff_reaches(to_key, from_key)
    }

    #[inline]
    fn valid_rec_pair(&self, from_genre: Genre, to_key: NodeKey, to_genre: Genre, from_key: NodeKey) -> bool {
        to_key != NodeKey::new(0, 0)
            && to_genre != Genre::Input
            && !(from_genre == Genre::Input && to_genre == Genre::Input)
            && !self.has_connection(from_key, to_key, true)
    }

    /// Adds a new feedforward or recurrent connection between two valid nodes.
    fn m_connection_add(&mut self) -> Option<Connection> {
        let mut rng = rand::rng();
        let make_recurrent = self.recurrence.0 && rng.random_ratio(1, 3);
        let n = self.nodes.len();
        if n == 0 {
            return None;
        }

        // Fast rejection sampling before building full candidate list
        for _ in 0..16 {
            let fi = rng.random_range(0..n);
            let ti = rng.random_range(0..n);
            let (fk, fn_) = &self.nodes[fi];
            let (tk, tn_) = &self.nodes[ti];
            let ok = if make_recurrent {
                self.valid_rec_pair(fn_.genre, *tk, tn_.genre, *fk)
            } else {
                self.valid_ff_pair(*fk, fn_.genre, *tk, tn_.genre)
            };
            if ok {
                let conn = Connection::new(*fk, *tk, make_recurrent);
                self.insert_conn_sorted(usize::MAX, conn.clone());
                return Some(conn);
            }
        }

        // Fallback: enumerate all valid pairs
        let mut candidates = Vec::new();
        for (fk, fn_) in &self.nodes {
            for (tk, tn_) in &self.nodes {
                let ok = if make_recurrent {
                    self.valid_rec_pair(fn_.genre, *tk, tn_.genre, *fk)
                } else {
                    self.valid_ff_pair(*fk, fn_.genre, *tk, tn_.genre)
                };
                if ok {
                    candidates.push((*fk, *tk));
                }
            }
        }

        let &(fk, tk) = candidates.choose(&mut rng)?;
        let conn = Connection::new(fk, tk, make_recurrent);
        self.insert_conn_sorted(usize::MAX, conn.clone());
        Some(conn)
    }

    /// Assigns missing global innovation numbers to temporary connections.
    pub fn correct_keys(&mut self, innov_id_1: usize, innov_id_2: usize) -> usize {
        let mut counter = 0;
        if let Some(c) = self.remove_conn_sorted(usize::MAX) {
            if self.insert_conn_sorted(innov_id_1, c).is_some() {
                panic!("Conn insert failed: duplicate innov_id_1 {}", innov_id_1);
            }
            counter += 1;
        }
        if let Some(c) = self.remove_conn_sorted(usize::MAX - 1) {
            if self.insert_conn_sorted(innov_id_2, c).is_some() {
                panic!("Conn insert failed: duplicate innov_id_2 {}", innov_id_2);
            }
            counter += 1;
        }
        counter
    }

    fn m_connection_weight(&mut self) {
        let mut rng = rand::rng();
        let Some((_, c)) = self
            .connections
            .iter_mut()
            .filter(|(_, c)| c.active)
            .choose(&mut rng)
        else {
            return;
        };

        let roll = rng.random_range(0..10);
        if roll == 0 {
            c.assign_weight(rng.random_range(-5.0..=5.0));
        } else if roll <= 7 {
            let std_dev = (4.0 / (self.generation + 4) as f32).max(0.20);
            let dist = Normal::new(0.0, std_dev).unwrap();
            c.assign_weight(c.weight + dist.sample(&mut rng));
        } else {
            let dist = Normal::new(0.0, 0.04).unwrap();
            c.assign_weight(c.weight + dist.sample(&mut rng));
        }
    }

    fn m_connection_gater_add(&mut self) {
        let mut rng = rand::rng();
        let Some(c_idx) = self
            .connections
            .iter()
            .enumerate()
            .filter(|(_, (_, c))| c.active && c.gater.is_none())
            .map(|(i, _)| i)
            .choose(&mut rng)
        else {
            return;
        };
        let from = self.connections[c_idx].1.from;
        let to = self.connections[c_idx].1.to;
        if let Some((gk, _)) = self
            .nodes
            .iter()
            .filter(|(k, _)| *k != to && *k != from && *k != NodeKey::new(0, 0))
            .choose(&mut rng)
        {
            let gk = *gk;
            self.connections[c_idx].1.gater = Some(gk);
        }
    }

    fn m_connection_gater_remove(&mut self) {
        let mut rng = rand::rng();
        if let Some((_, c)) = self
            .connections
            .iter_mut()
            .filter(|(_, c)| c.gater.is_some())
            .choose(&mut rng)
        {
            c.gater = None;
        }
    }

    fn m_connection_disable(&mut self) {
        let mut rng = rand::rng();
        if let Some((_, c)) = self
            .connections
            .iter_mut()
            .filter(|(_, c)| c.active)
            .choose(&mut rng)
        {
            c.active = false;
        }
    }

    fn m_connection_enable(&mut self) {
        let mut rng = rand::rng();
        let candidates: Vec<usize> = self
            .connections
            .iter()
            .enumerate()
            .filter(|(_, (_, c))| !c.active && (c.recurrent || !self.ff_reaches(c.to, c.from)))
            .map(|(idx, _)| idx)
            .collect();
        if let Some(&idx) = candidates.choose(&mut rng) {
            self.connections[idx].1.active = true;
        }
    }

    fn m_node_func(&mut self) {
        let mut rng = rand::rng();
        if let Some((_, n)) = self
            .nodes
            .iter_mut()
            .filter(|(_, n)| n.genre == Genre::Hidden)
            .choose(&mut rng)
        {
            n.act_func = ActFunc::random(&self.functions_allowed);
        }
    }

    fn m_node_alpha(&mut self) {
        let mut rng = rand::rng();
        let Some((_, n)) = self
            .nodes
            .iter_mut()
            .filter(|(_, n)| n.genre != Genre::Input)
            .choose(&mut rng)
        else {
            return;
        };
        let roll = rng.random_range(0..20);
        if roll < 3 {
            n.alpha = 1.0;
        } else if roll < 6 {
            n.alpha = 10.0f32.powf(rng.random_range(-3.0..=0.0)).clamp(0.001, 1.0);
        } else {
            let dist = Normal::new(0.0, 0.6).unwrap();
            let delta: f32 = dist.sample(&mut rng);
            n.alpha = (n.alpha * delta.exp()).clamp(0.001, 1.0);
        }
    }

    fn m_node_mem_gater_add(&mut self) {
        let mut rng = rand::rng();
        let n_idx = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, (_, n))| n.genre != Genre::Input && n.mem_gater.is_none())
            .map(|(i, _)| i)
            .choose(&mut rng)
            .or_else(|| {
                self.nodes
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, n))| n.genre != Genre::Input)
                    .map(|(i, _)| i)
                    .choose(&mut rng)
            });
        let Some(n_idx) = n_idx else {
            return;
        };
        let target_key = self.nodes[n_idx].0;
        // Prefer Hidden nodes as memory gaters when available (they can threshold sum to 0..1);
        // fall back to any non-bias node.
        let hidden_gater = if rng.random_bool(0.7) {
            self.nodes
                .iter()
                .filter(|(k, n)| n.genre == Genre::Hidden && *k != target_key)
                .choose(&mut rng)
        } else {
            None
        };
        let g_key = match hidden_gater.or_else(|| {
            self.nodes
                .iter()
                .filter(|(k, _)| *k != NodeKey::new(0, 0) && *k != target_key)
                .choose(&mut rng)
        }) {
            Some((k, _)) => *k,
            None => return,
        };
        self.nodes[n_idx].1.mem_gater = Some(g_key);
        if rng.random_bool(0.5) {
            self.nodes[n_idx].1.alpha = 1.0;
        }
    }

    fn m_node_mem_gater_remove(&mut self) {
        let mut rng = rand::rng();
        if let Some((_, n)) = self
            .nodes
            .iter_mut()
            .filter(|(_, n)| n.mem_gater.is_some())
            .choose(&mut rng)
        {
            n.mem_gater = None;
        }
    }

    fn m_connection_plasticity(&mut self) {
        let mut rng = rand::rng();
        let Some((_, c)) = self
            .connections
            .iter_mut()
            .filter(|(_, c)| c.active)
            .choose(&mut rng)
        else {
            return;
        };
        if c.plasticity.abs() >= PLASTICITY_EPS {
            let roll = rng.random_range(0..20);
            if roll < 5 {
                c.plasticity = 0.0;
                c.modulator = None;
            } else {
                let dp = Normal::new(0.0, 0.12).unwrap();
                let dd = Normal::new(0.0, 0.4).unwrap();
                let dp_s: f32 = dp.sample(&mut rng);
                let dd_s: f32 = dd.sample(&mut rng);
                let next_p = (c.plasticity + dp_s).clamp(-1.0, 1.0);
                if next_p.abs() < PLASTICITY_EPS {
                    c.plasticity = 0.0;
                    c.modulator = None;
                } else {
                    c.plasticity = next_p;
                    c.plasticity_decay = (c.plasticity_decay * dd_s.exp()).clamp(0.0005, 0.2);
                }
            }
        } else {
            let sign = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
            c.plasticity = sign * rng.random_range(0.05..=0.45);
            c.plasticity_decay = 10.0f32.powf(rng.random_range(-3.0..=-0.8)).clamp(0.0005, 0.2);
        }
    }

    fn m_connection_modulator(&mut self) {
        let mut rng = rand::rng();
        let c_idx = self
            .connections
            .iter()
            .enumerate()
            .filter(|(_, (_, c))| c.active && c.plasticity.abs() >= PLASTICITY_EPS)
            .map(|(i, _)| i)
            .choose(&mut rng)
            .or_else(|| {
                self.connections
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, c))| c.active)
                    .map(|(i, _)| i)
                    .choose(&mut rng)
            });
        let Some(c_idx) = c_idx else {
            return;
        };

        if self.connections[c_idx].1.plasticity.abs() < PLASTICITY_EPS {
            let sign = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
            self.connections[c_idx].1.plasticity = sign * rng.random_range(0.08..=0.35);
            self.connections[c_idx].1.plasticity_decay =
                10.0f32.powf(rng.random_range(-3.0..=-0.8)).clamp(0.0005, 0.2);
        }
        if rng.random_bool(0.25) {
            self.connections[c_idx].1.modulator = None;
        } else if let Some((mk, _)) = self
            .nodes
            .iter()
            .filter(|(k, _)| *k != NodeKey::new(0, 0))
            .choose(&mut rng)
        {
            let mk = *mk;
            self.connections[c_idx].1.modulator = Some(mk);
        }
    }

    /// Kept for backwards source compatibility; no longer needed with flat topology.
    #[inline]
    pub fn free_nodes_calc(&mut self) {}

    /// Assigns evaluation layers using flat index arrays (feedforward Kahn BFS + recurrent attachment)
    /// and compiles the execution schedule.
    pub fn sort_layers(&mut self) {
        let n = self.nodes.len();
        self.layer_order.clear();
        self.idle.clear();
        if n == 0 {
            self.compile();
            return;
        }

        let mut layer_0 = Vec::new();
        let mut layer_o = Vec::new();
        let mut assigned = vec![false; n];
        let mut node_layer = vec![usize::MAX; n];

        for (idx, (k, node)) in self.nodes.iter().enumerate() {
            match node.genre {
                Genre::Input => {
                    layer_0.push(*k);
                    assigned[idx] = true;
                    node_layer[idx] = 0;
                }
                Genre::Output => {
                    layer_o.push(*k);
                    assigned[idx] = true;
                }
                Genre::Hidden => {}
            }
        }

        // Collect active feedforward predecessors and all-edge predecessors per node index
        let mut ff_preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut all_preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (_, c) in &self.connections {
            if !c.active {
                continue;
            }
            if c.recurrent && !self.recurrence.0 {
                continue;
            }
            let (Some(fi), Some(ti)) = (self.node_index(&c.from), self.node_index(&c.to)) else {
                continue;
            };
            all_preds[ti].push(fi);
            if !c.recurrent {
                ff_preds[ti].push(fi);
            }
        }

        self.layer_order.push(layer_0);

        // Iteratively build hidden layers whose feedforward predecessors are all assigned
        loop {
            let mut next_layer_indices = Vec::new();
            for idx in 0..n {
                if assigned[idx] {
                    continue;
                }
                let preds = &ff_preds[idx];
                if !preds.is_empty() && preds.iter().all(|&p| assigned[p]) {
                    next_layer_indices.push(idx);
                }
            }
            if next_layer_indices.is_empty() {
                break;
            }
            let layer_idx = self.layer_order.len();
            let mut layer_keys = Vec::with_capacity(next_layer_indices.len());
            for idx in next_layer_indices {
                assigned[idx] = true;
                node_layer[idx] = layer_idx;
                layer_keys.push(self.nodes[idx].0);
            }
            self.layer_order.push(layer_keys);
        }

        // Attach hidden nodes that only have recurrent (or mixed cyclic) incoming edges
        loop {
            let mut glued: Vec<(usize, usize)> = Vec::new();
            for idx in 0..n {
                if assigned[idx] {
                    continue;
                }
                let mut target_layer = None;
                for &p in &all_preds[idx] {
                    if node_layer[p] != usize::MAX {
                        target_layer = Some(target_layer.map_or(node_layer[p], |cur: usize| cur.max(node_layer[p])));
                    }
                }
                if let Some(l) = target_layer {
                    glued.push((idx, l));
                }
            }
            if glued.is_empty() {
                break;
            }
            for (idx, l) in glued {
                assigned[idx] = true;
                node_layer[idx] = l;
                self.layer_order[l].push(self.nodes[idx].0);
            }
        }

        // Any still-unassigned hidden nodes are orphaned/idle
        for idx in 0..n {
            if !assigned[idx] {
                self.idle.push(self.nodes[idx].0);
            }
        }

        // Output layer always goes last
        let out_layer_idx = self.layer_order.len();
        for (idx, (_, node)) in self.nodes.iter().enumerate() {
            if node.genre == Genre::Output {
                node_layer[idx] = out_layer_idx;
            }
        }
        self.layer_order.push(layer_o);

        self.compile();
    }

    pub fn get_outputs(&self) -> &Vec<f32> {
        &self.outputs
    }

    pub fn get_pruning(&self) -> &(bool, f32) {
        &self.pruning
    }

    pub fn set_pruning(&mut self, enabled: bool, ratio: f32) {
        self.pruning = (enabled, ratio);
    }

    pub fn get_plasticity(&self) -> bool {
        self.plasticity
    }

    pub fn set_plasticity(&mut self, enabled: bool) {
        self.plasticity = enabled;
        if enabled && self.chances[11] == 0 && self.chances[12] == 0 {
            self.chances[11] = 8;
            self.chances[12] = 6;
        }
        self.compile();
    }

    pub fn get_chances(&self) -> &[usize; MUTATION_COUNT] {
        &self.chances
    }

    pub fn set_chances(&mut self, ch: &[usize]) {
        let count = ch.len().min(MUTATION_COUNT);
        self.chances[..count].copy_from_slice(&ch[..count]);
    }

    /// Save NN to TOML file.
    pub fn save(&self, path: &str) {
        let toml = toml::to_string(&self).unwrap();
        let mut file = File::create(path).unwrap();
        file.write_all(toml.as_bytes()).unwrap();
    }

    /// Load NN from TOML file and compile execution schedule.
    pub fn load(&mut self, path: &str) {
        let mut toml = String::new();
        let mut file = File::open(path).unwrap();
        file.read_to_string(&mut toml).unwrap();
        let mut decoded: NN = toml::from_str(&toml).unwrap();
        decoded.nodes.sort_by_key(|(k, _)| *k);
        decoded.connections.sort_by_key(|(k, _)| *k);
        decoded.sort_layers();
        *self = decoded;
    }
}

impl fmt::Debug for NN {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut l = "---NN--- \nNodes: \n".to_string();
        for (i, n) in &self.nodes {
            l += &format!("{:?} {:?}\n", i, n);
        }
        l += "Connections: \n";
        for (id, c) in &self.connections {
            l += &format!("{:>4} {:?}\n", id, c);
        }
        l += "Order: ";
        for layer in &self.layer_order {
            l += "[ ";
            for k in layer {
                l += &k.to_string();
            }
            l += "]";
        }
        l += "\nIdle: [ ";
        for k in &self.idle {
            l += &k.to_string();
        }
        l += "]\nOutputs: [ ";
        for o in &self.outputs {
            l += &format!("{:>+.3}, ", o);
        }
        l += "]\n";
        l += &format!("Gen: {}\n", self.generation);
        l += &format!("Chances: {:?}\n", self.chances);
        l += &format!(
            "Recurrence: {}| {:>.2}, Plasticity: {}\n",
            self.recurrence.0, self.recurrence.1, self.plasticity
        );
        l += &format!("Species: {}\n", self.species);
        l += &format!("Fitness: {:.3}\n", self.fitness);
        write!(fmt, "{}", l)
    }
}
