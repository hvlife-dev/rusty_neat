use core::fmt;
use std::{
    collections::{HashMap, VecDeque},
    hash::BuildHasher,
};
use rand_distr::{Distribution, weighted::WeightedIndex};
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::{
    ActFunc, Connection,
    nn::{MUTATION_COUNT, NN},
    node::NodeKey,
};

#[inline]
fn sanitize_fitness(f: f32) -> f32 {
    if f.is_finite() { f } else { 0.0 }
}

/// Single species data.
#[derive(Clone)]
pub struct Species {
    pub fitness: f32,
    pub best_fitness: f32,
    pub stagnant_gens: usize,
    pub size: usize,
    pub offspring: usize,
    pub rep_key: Option<usize>,
    history_fitness: VecDeque<f32>,
}

impl Species {
    pub fn new(fitness: f32) -> Self {
        let f = sanitize_fitness(fitness);
        Self {
            fitness: f,
            best_fitness: f,
            stagnant_gens: 0,
            size: 0,
            offspring: 0,
            rep_key: None,
            history_fitness: VecDeque::from_iter(std::iter::repeat(0.0).take(20)),
        }
    }
}

impl fmt::Debug for Species {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            fmt,
            "[{}:{}, f:{:>.1}, stag:{}]",
            self.size, self.offspring, self.fitness, self.stagnant_gens
        )
    }
}

/// Struct for handling real-time neuroevolution.
/// Time isn't divided by generations, instead each entity produces offspring on-the-run.
/// Great for ecosystem simulation and faction/family dynamics.
pub struct NeatContinous {
    /// Map of all active networks by agent ID.
    pub agents: FxHashMap<usize, NN>,
    /// First free innovation number.
    pub innov_id: usize,
    /// If connection has the same source, destination, and recurrency, it has the same ID.
    pub innov_table: FxHashMap<(NodeKey, NodeKey, bool), usize>,
    /// Below this threshold agents are assigned to the same species.
    pub species_threshold: f32,
    /// Desired amount of species in ecosystem.
    pub species_amount: usize,
    /// Map of all non-empty species.
    pub species_table: FxHashMap<usize, Species>,
    /// Automatic organic bloat removal `(enabled, probability_per_mutation)` with no hard size cap.
    pub auto_prune: (bool, f32),
    next_agent_id: usize,
}

impl NeatContinous {
    /// Each agent is a clone, but with its own (random) initial genes.
    pub fn new(agent: &NN, size: usize, species_amount: usize) -> Self {
        let mut agents = FxHashMap::default();
        agents.reserve(size);
        for k in 0..size {
            agents.insert(k, agent.clone());
        }
        let io_base = agent.size.0 + agent.size.1 + 1 + agent.size_free.0 + agent.size_free.1;
        let max_existing = agent
            .connections
            .iter()
            .filter(|(id, _)| *id < usize::MAX - 1)
            .map(|(id, _)| *id + 1)
            .max()
            .unwrap_or(0);
        let mut innov_table = FxHashMap::default();
        for (id, c) in &agent.connections {
            if *id < usize::MAX - 1 {
                innov_table.insert((c.from, c.to, c.recurrent), *id);
            }
        }
        let mut s = Self {
            agents,
            innov_id: io_base.max(max_existing),
            innov_table,
            species_threshold: 3.0,
            species_amount: species_amount.max(1),
            species_table: FxHashMap::default(),
            auto_prune: (true, 0.14),
            next_agent_id: size,
        };

        let mut init_chances = [0usize; MUTATION_COUNT];
        init_chances[1] = 1;
        s.agents.par_iter_mut().for_each(|(_, a)| {
            a.set_chances(&init_chances);
            a.recurrence.0 = false;
        });
        let keys: Vec<usize> = s.agents.keys().cloned().collect();
        for _ in 0..=(agent.size.0 + agent.size.1) / 2 {
            for k in &keys {
                s.mutate(k);
            }
        }
        let orig_chances = *agent.get_chances();
        let orig_plast = agent.get_plasticity();
        s.agents.par_iter_mut().for_each(|(_, a)| {
            a.set_chances(&orig_chances);
            a.recurrence = agent.recurrence;
            a.set_plasticity(orig_plast);
            a.compile();
        });
        s
    }

    #[inline]
    fn alloc_agent_id(&mut self) -> usize {
        let id = self.next_agent_id;
        self.next_agent_id += 1;
        id
    }

    /// Inserts an external/pre-saved `NN` into the continuous population, registering any new
    /// innovation IDs and allocating a collision-free agent key.
    pub fn insert_agent(&mut self, mut nn: NN) -> usize {
        for &(id, ref c) in &nn.connections {
            if id < usize::MAX - 1 {
                self.innov_table
                    .entry((c.from, c.to, c.recurrent))
                    .or_insert(id);
                if id >= self.innov_id {
                    self.innov_id = id + 1;
                }
            }
        }
        nn.compile();
        let key = self.alloc_agent_id();
        self.agents.insert(key, nn);
        key
    }

    #[inline]
    fn register_innovations(
        &mut self,
        n_conn: Option<Connection>,
        n_node: Option<(Connection, Connection)>,
    ) -> (usize, usize, usize) {
        let mut count = 0usize;
        let mut id0 = 0usize;
        let mut id1 = 0usize;

        if let Some(current) = n_conn {
            id0 = *self
                .innov_table
                .entry((current.from, current.to, current.recurrent))
                .or_insert_with(|| {
                    let id = self.innov_id;
                    self.innov_id += 1;
                    id
                });
            count = 1;
        } else if let Some((c0, c1)) = n_node {
            id0 = *self
                .innov_table
                .entry((c0.from, c0.to, c0.recurrent))
                .or_insert_with(|| {
                    let id = self.innov_id;
                    self.innov_id += 1;
                    id
                });
            id1 = *self
                .innov_table
                .entry((c1.from, c1.to, c1.recurrent))
                .or_insert_with(|| {
                    let id = self.innov_id;
                    self.innov_id += 1;
                    id
                });
            count = 2;
        }
        (count, id0, id1)
    }

    /// Panics if any agent has no free space.
    pub fn add_input(&mut self) {
        if !self.agents.values_mut().all(|a| a.add_input()) {
            panic!("No more space for inputs")
        }
    }

    /// Panics if any agent has no free space.
    pub fn add_output(&mut self, func: &ActFunc) {
        if !self.agents.values_mut().all(|a| a.add_output(func)) {
            panic!("No more space for outputs")
        }
    }

    /// Removes a dead agent and updates species counts in O(1).
    pub fn remove(&mut self, key: &usize) -> Option<NN> {
        let removed = self.agents.remove(key)?;
        if let Some(s) = self.species_table.get_mut(&removed.species) {
            if s.rep_key == Some(*key) {
                s.rep_key = None;
            }
            if s.size > 1 {
                s.size -= 1;
            } else {
                self.species_table.remove(&removed.species);
            }
        }
        Some(removed)
    }

    /// Creates new agent by crossing `key` with another from the same species.
    /// Assign species right after with `species_assign` if speciation drift tracking is desired.
    pub fn offspring(&mut self, key: &usize) -> usize {
        let agent_0 = self.agents.get(key).unwrap();
        let (keys, fs): (Vec<usize>, Vec<f32>) = self
            .agents
            .iter()
            .filter(|(_, a)| a.species == agent_0.species)
            .map(|(k, a)| (*k, sanitize_fitness(a.fitness).max(0.0) + 1e-4))
            .collect();

        if keys.is_empty() {
            return self.offspring_asexual(key);
        }

        let mut rng = rand::rng();
        let dist = WeightedIndex::new(&fs).unwrap();
        let mate_key = keys[dist.sample(&mut rng)];
        let agent_1 = self.agents.get(&mate_key).unwrap();

        let mut child = agent_0.crossover(agent_1);
        child.active = true;
        child.fitness = 0.0;
        let child_key = self.alloc_agent_id();
        self.agents.insert(child_key, child);
        self.mutate(&child_key);
        child_key
    }

    /// Creates new agent by crossing two explicitly chosen parents (e.g. nearby faction mates).
    pub fn offspring_with(&mut self, parent_a: &usize, parent_b: &usize) -> usize {
        let agent_a = self.agents.get(parent_a).unwrap();
        let agent_b = self.agents.get(parent_b).unwrap();
        let mut child = agent_a.crossover(agent_b);
        child.active = true;
        child.fitness = 0.0;
        let child_key = self.alloc_agent_id();
        self.agents.insert(child_key, child);
        self.mutate(&child_key);
        child_key
    }

    /// Creates new agent by cloning and mutating a single parent (resets memory & fast-weights).
    pub fn offspring_asexual(&mut self, parent: &usize) -> usize {
        let mut child = self.agents.get(parent).unwrap().clone();
        child.reset_state();
        child.elite_shield = false;
        child.active = true;
        child.fitness = 0.0;
        let child_key = self.alloc_agent_id();
        self.agents.insert(child_key, child);
        self.mutate(&child_key);
        child_key
    }

    /// Enables or disables automatic organic optimization during mutations.
    pub fn set_auto_prune(&mut self, enabled: bool, prob: f32) {
        self.auto_prune = (enabled, prob.clamp(0.0, 1.0));
    }

    /// Runs lossless/near-lossless structural optimization on a single agent and registers
    /// any newly created bypass innovation ID.
    pub fn optimize_agent(&mut self, key: &usize) {
        let Some(agent) = self.agents.get_mut(key) else {
            return;
        };
        let repl = agent.optimize_structure(0.015);
        if repl.is_some() {
            let (count, id0, id1) = self.register_innovations(repl, None);
            if count > 0 {
                let agent = self.agents.get_mut(key).unwrap();
                assert_eq!(agent.correct_keys(id0, id1), count);
                agent.compile();
            }
        }
    }

    /// Mutates agent and corrects innovation numbers (if needed).
    pub fn mutate(&mut self, key: &usize) {
        let (n_conn, n_node) = {
            let agent = self.agents.get_mut(key).unwrap();
            agent.mutate()
        };
        let (count, id0, id1) = self.register_innovations(n_conn, n_node);
        if count > 0 {
            let agent = self.agents.get_mut(key).unwrap();
            assert_eq!(agent.correct_keys(id0, id1), count);
            agent.compile();
        }
        if self.auto_prune.0 && !self.agents[key].get_pruning().0 {
            let prob = self.auto_prune.1;
            let repl = {
                let agent = self.agents.get_mut(key).unwrap();
                agent.auto_prune_step(prob)
            };
            if repl.is_some() {
                let (pcount, pid0, pid1) = self.register_innovations(repl, None);
                if pcount > 0 {
                    let agent = self.agents.get_mut(key).unwrap();
                    assert_eq!(agent.correct_keys(pid0, pid1), pcount);
                    agent.compile();
                }
            }
        }
    }

    /// Assigns agent to the closest species representative (with a home-lineage tie-breaker),
    /// creating a new species only if beyond `species_threshold`.
    pub fn species_assign(&mut self, key: &usize) -> usize {
        let (home_sid, reference_fitness) = {
            let r = self.agents.get(key).unwrap();
            (r.species, r.fitness)
        };
        let reference = self.agents.get(key).unwrap();
        let mut best_match: Option<(usize, f32)> = None;
        let mut stale_sids = Vec::new();
        let mut updated_reps: Vec<(usize, usize)> = Vec::new();

        let mut ordered_species: Vec<(usize, Option<usize>)> = self
            .species_table
            .iter()
            .map(|(&sid, s)| (sid, s.rep_key))
            .collect();
        ordered_species.sort_unstable_by_key(|&(sid, _)| sid);

        for (sid, rep_opt) in ordered_species {
            let rep_found = rep_opt
                .filter(|rk| rk != key)
                .and_then(|rk| self.agents.get(&rk).filter(|a| a.species == sid).map(|a| (rk, a)))
                .or_else(|| {
                    self.agents
                        .iter()
                        .find(|(ak, a)| *ak != key && a.species == sid)
                        .map(|(&ak, a)| (ak, a))
                });

            if let Some((rk, rep_nn)) = rep_found {
                if rep_opt != Some(rk) {
                    updated_reps.push((sid, rk));
                }
                let raw_dist = rep_nn.compare(reference, 1.0, 1.0, 0.4, 1.0);
                let eff_dist = if sid == home_sid {
                    raw_dist * 0.88
                } else {
                    raw_dist
                };
                if raw_dist < self.species_threshold
                    && best_match.is_none_or(|(_, bd)| eff_dist < bd)
                {
                    best_match = Some((sid, eff_dist));
                }
            } else {
                stale_sids.push(sid);
            }
        }

        for sid in stale_sids {
            self.species_table.remove(&sid);
        }
        for (sid, rk) in updated_reps {
            if let Some(st) = self.species_table.get_mut(&sid) {
                st.rep_key = Some(rk);
            }
        }

        let sp = if let Some((sid, _)) = best_match {
            sid
        } else {
            let uuid = self.species_table.keys().max().unwrap_or(&0) + 1;
            let mut sp = Species::new(reference_fitness);
            sp.rep_key = Some(*key);
            self.species_table.insert(uuid, sp);
            uuid
        };

        self.agents.get_mut(key).unwrap().species = sp;
        if let Some(st) = self.species_table.get_mut(&sp) {
            st.size += 1;
        }
        self.species_threshold_correct();
        sp
    }

    /// Assigns a newborn agent directly to a fixed lineage species without cross-faction
    /// reassignment or threshold adjustment.
    pub fn assign_fixed_species(&mut self, key: usize, species_id: usize) {
        let fitness = if let Some(agent) = self.agents.get_mut(&key) {
            agent.species = species_id;
            agent.fitness
        } else {
            return;
        };
        let entry = self
            .species_table
            .entry(species_id)
            .or_insert_with(|| {
                let mut sp = Species::new(fitness);
                sp.rep_key = Some(key);
                sp
            });
        if entry.rep_key.is_none() {
            entry.rep_key = Some(key);
        }
        entry.size += 1;
    }

    /// Allocates a new species ID for a founder or schism child and updates species counts.
    pub fn register_new_species(&mut self, founder_key: usize) -> usize {
        let old_sid = self.agents.get(&founder_key).map(|a| a.species);
        let fitness = self
            .agents
            .get(&founder_key)
            .map(|a| a.fitness)
            .unwrap_or(0.0);
        let uuid = self.species_table.keys().max().copied().unwrap_or(0) + 1;

        if let Some(osid) = old_sid
            && let Some(old_sp) = self.species_table.get_mut(&osid)
            && old_sp.size > 0
        {
            if old_sp.rep_key == Some(founder_key) {
                old_sp.rep_key = None;
            }
            old_sp.size -= 1;
            if old_sp.size == 0 {
                self.species_table.remove(&osid);
            }
        }

        if let Some(agent) = self.agents.get_mut(&founder_key) {
            agent.species = uuid;
        }
        let mut sp = Species::new(fitness);
        sp.rep_key = Some(founder_key);
        sp.size = 1;
        self.species_table.insert(uuid, sp);
        uuid
    }

    /// Computes genetic compatibility distance from `key` to `species_id`'s representative.
    pub fn species_distance_to_rep(&self, key: usize, species_id: usize) -> f32 {
        let Some(agent) = self.agents.get(&key) else {
            return 0.0;
        };
        let rep = self
            .species_table
            .get(&species_id)
            .and_then(|s| s.rep_key)
            .filter(|rk| *rk != key)
            .and_then(|rk| self.agents.get(&rk).filter(|a| a.species == species_id))
            .or_else(|| {
                self.agents
                    .iter()
                    .find(|(ak, a)| **ak != key && a.species == species_id)
                    .map(|(_, a)| a)
            });
        rep.map(|r| r.compare(agent, 1.0, 1.0, 0.4, 1.0))
            .unwrap_or(0.0)
    }

    /// Corrects threshold to hit target amount of species.
    pub fn species_threshold_correct(&mut self) {
        if self.species_amount > self.species_table.len() + 1 {
            self.species_threshold -= 0.02;
        } else if self.species_amount < self.species_table.len().saturating_sub(1) {
            self.species_threshold += 0.02;
        }
        self.species_threshold = self.species_threshold.clamp(0.1, 12.0);
    }

    fn species_prune(&mut self) {
        for s in self.species_table.values_mut() {
            s.size = 0;
        }
        for a in self.agents.values() {
            if let Some(s) = self.species_table.get_mut(&a.species) {
                s.size += 1;
            }
        }
        self.species_table.retain(|_, s| s.size > 0);
    }

    /// Speciates the entire population; in continuous mode typically used at init.
    pub fn speciate(&mut self) {
        self.species_prune();
        let all_keys: Vec<usize> = self.agents.keys().cloned().collect();
        let mut reps: Vec<(usize, NN)> = Vec::new();

        for (&sid, _) in &self.species_table {
            if let Some((_, rep)) = self
                .agents
                .iter()
                .filter(|(_, a)| a.species == sid)
                .max_by(|a, b| {
                    sanitize_fitness(a.1.fitness)
                        .partial_cmp(&sanitize_fitness(b.1.fitness))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
            {
                reps.push((sid, rep.clone()));
            }
        }

        let thresh = self.species_threshold;
        let assignments: Vec<(usize, Option<usize>)> = all_keys
            .par_iter()
            .map(|k| {
                let agent = &self.agents[k];
                let matched = reps
                    .iter()
                    .find(|(_, rep)| rep.compare(agent, 1.0, 1.0, 0.4, 1.0) < thresh)
                    .map(|(sid, _)| *sid);
                (*k, matched)
            })
            .collect();

        for s in self.species_table.values_mut() {
            s.size = 0;
        }
        let mut unmatched = Vec::new();
        for (k, matched) in assignments {
            if let Some(sid) = matched {
                self.agents.get_mut(&k).unwrap().species = sid;
                let st = self.species_table.get_mut(&sid).unwrap();
                st.size += 1;
                if st.rep_key.is_none() {
                    st.rep_key = Some(k);
                }
            } else {
                unmatched.push(k);
            }
        }
        self.species_table.retain(|_, s| s.size > 0);

        let mut uuid = self.species_table.keys().max().unwrap_or(&0) + 1;
        while !unmatched.is_empty() {
            let leader_key = unmatched.swap_remove(0);
            let leader = self.agents[&leader_key].clone();
            let mut sp = Species::new(leader.fitness);
            sp.size = 1;
            sp.rep_key = Some(leader_key);
            self.agents.get_mut(&leader_key).unwrap().species = uuid;

            let mut i = 0;
            while i < unmatched.len() {
                let cand_key = unmatched[i];
                if leader.compare(&self.agents[&cand_key], 1.0, 1.0, 0.4, 1.0) < thresh {
                    self.agents.get_mut(&cand_key).unwrap().species = uuid;
                    sp.size += 1;
                    unmatched.swap_remove(i);
                } else {
                    i += 1;
                }
            }
            self.species_table.insert(uuid, sp);
            uuid += 1;
        }

        self.species_threshold_correct();
    }

    /// Removes agents that do not have an input vector.
    pub fn check_integrity<V: AsRef<[f32]>, S: BuildHasher>(
        &mut self,
        inputs: &HashMap<usize, V, S>,
    ) {
        if inputs.len() == self.agents.len() && self.agents.keys().all(|k| inputs.contains_key(k))
        {
            return;
        }
        let dead: Vec<usize> = self
            .agents
            .keys()
            .filter(|k| !inputs.contains_key(*k))
            .cloned()
            .collect();
        for k in dead {
            self.remove(&k);
        }
    }

    /// Takes inputs for each agent and runs them in parallel.
    pub fn forward<V: AsRef<[f32]> + Sync, S: BuildHasher + Sync>(
        &mut self,
        inputs: &HashMap<usize, V, S>,
    ) {
        self.agents.par_iter_mut().for_each(|(k, a)| {
            if a.active {
                if let Some(inp) = inputs.get(k) {
                    a.process_network(inp.as_ref());
                }
            }
        });
    }

    /// Evaluates a single agent by key.
    pub fn forward_one(&mut self, key: &usize, input: &[f32]) -> Option<&[f32]> {
        let a = self.agents.get_mut(key)?;
        if a.active {
            Some(a.process_network(input).as_slice())
        } else {
            Some(a.get_outputs().as_slice())
        }
    }

    /// Gets single network's output values.
    pub fn get_outputs(&self, key: &usize) -> &Vec<f32> {
        self.agents.get(key).unwrap().get_outputs()
    }

    /// Enables or disables structural pruning across all agents.
    pub fn set_pruning(&mut self, enabled: bool, ratio: f32) {
        self.agents
            .par_iter_mut()
            .for_each(|(_, a)| a.set_pruning(enabled, ratio));
    }

    /// Enables or disables neuromodulated plasticity across all agents.
    pub fn set_plasticity(&mut self, enabled: bool) {
        self.agents
            .par_iter_mut()
            .for_each(|(_, a)| a.set_plasticity(enabled));
    }
}

/// Struct for handling generation-based neuroevolution.
/// Time is divided into evaluation runs; great for training networks on well-defined tasks.
pub struct NeatIntermittent {
    pub agents: Vec<NN>,
    /// Target population size.
    pub size: usize,
    /// First free innovation number.
    pub innov_id: usize,
    /// If connection has the same source, destination, and recurrency, it has the same ID.
    pub innov_table: FxHashMap<(NodeKey, NodeKey, bool), usize>,
    /// Below this threshold agents are assigned to the same species.
    pub species_threshold: f32,
    /// Desired amount of species in population.
    pub species_amount: usize,
    /// Map of all non-empty species.
    pub species_table: FxHashMap<usize, Species>,
}

impl NeatIntermittent {
    /// Each agent is a clone, but with its own (random) initial genes.
    pub fn new(agent: &NN, size: usize, species_amount: usize) -> Self {
        let agents = vec![agent.clone(); size];
        let io_base = agent.size.0 + agent.size.1 + 1 + agent.size_free.0 + agent.size_free.1;
        let max_existing = agent
            .connections
            .iter()
            .filter(|(id, _)| *id < usize::MAX - 1)
            .map(|(id, _)| *id + 1)
            .max()
            .unwrap_or(0);
        let mut innov_table = FxHashMap::default();
        for (id, c) in &agent.connections {
            if *id < usize::MAX - 1 {
                innov_table.insert((c.from, c.to, c.recurrent), *id);
            }
        }
        let mut s = Self {
            agents,
            size,
            innov_id: io_base.max(max_existing),
            innov_table,
            species_threshold: 3.0,
            species_amount: species_amount.max(1),
            species_table: FxHashMap::default(),
        };

        let mut init_chances = [0usize; MUTATION_COUNT];
        init_chances[1] = 1;
        s.agents
            .par_iter_mut()
            .for_each(|a| a.set_chances(&init_chances));
        for _ in 0..=(agent.size.0 + agent.size.1) / 2 {
            s.mutate(None);
        }
        let orig_chances = *agent.get_chances();
        let orig_plast = agent.get_plasticity();
        s.agents.par_iter_mut().for_each(|a| {
            a.set_chances(&orig_chances);
            a.set_plasticity(orig_plast);
            a.compile();
        });
        s
    }

    /// Panics if any agent has no free space.
    pub fn add_input(&mut self) {
        if !self.agents.iter_mut().all(|a| a.add_input()) {
            panic!("No more space for inputs")
        }
    }

    /// Panics if any agent has no free space.
    pub fn add_output(&mut self, func: &ActFunc) {
        if !self.agents.iter_mut().all(|a| a.add_output(func)) {
            panic!("No more space for outputs")
        }
    }

    /// Mutates agents and corrects innovation numbers.
    /// If `single` is provided, only the agent at that index is mutated.
    pub fn mutate(&mut self, single: Option<usize>) {
        let mut all_n_conn: Vec<(usize, Connection)> = Vec::new();
        let mut all_n_node: Vec<(usize, (Connection, Connection))> = Vec::new();

        match single {
            Some(i) => {
                let (n_conn, n_node) = self.agents[i].mutate();
                if let Some(c) = n_conn {
                    all_n_conn.push((i, c));
                }
                if let Some(n) = n_node {
                    all_n_node.push((i, n));
                }
            }
            None => {
                let results: Vec<(usize, (Option<Connection>, Option<(Connection, Connection)>))> =
                    self.agents
                        .par_iter_mut()
                        .enumerate()
                        .map(|(i, a)| (i, a.mutate()))
                        .collect();

                for (i, (n_conn, n_node)) in results {
                    if let Some(c) = n_conn {
                        all_n_conn.push((i, c));
                    }
                    if let Some(n) = n_node {
                        all_n_node.push((i, n));
                    }
                }
            }
        }

        for (agent_idx, current) in all_n_conn {
            let id = *self
                .innov_table
                .entry((current.from, current.to, current.recurrent))
                .or_insert_with(|| {
                    let id = self.innov_id;
                    self.innov_id += 1;
                    id
                });
            assert_eq!(self.agents[agent_idx].correct_keys(id, 0), 1);
            self.agents[agent_idx].compile();
        }

        for (agent_idx, (c0, c1)) in all_n_node {
            let id0 = *self
                .innov_table
                .entry((c0.from, c0.to, c0.recurrent))
                .or_insert_with(|| {
                    let id = self.innov_id;
                    self.innov_id += 1;
                    id
                });
            let id1 = *self
                .innov_table
                .entry((c1.from, c1.to, c1.recurrent))
                .or_insert_with(|| {
                    let id = self.innov_id;
                    self.innov_id += 1;
                    id
                });
            assert_eq!(self.agents[agent_idx].correct_keys(id0, id1), 2);
            self.agents[agent_idx].compile();
        }
    }

    /// Assigns all agents to species in parallel and corrects threshold.
    pub fn speciate(&mut self) {
        // Select best-fitness representative for each existing species
        let mut reps: Vec<(usize, NN)> = Vec::new();
        for (&sid, _) in &self.species_table {
            if let Some(rep) = self
                .agents
                .iter()
                .filter(|a| a.species == sid)
                .max_by(|a, b| {
                    sanitize_fitness(a.fitness)
                        .partial_cmp(&sanitize_fitness(b.fitness))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
            {
                reps.push((sid, rep.clone()));
            }
        }

        let thresh = self.species_threshold;
        let matches: Vec<Option<usize>> = self
            .agents
            .par_iter()
            .map(|a| {
                reps.iter()
                    .find(|(_, rep)| rep.compare(a, 1.0, 1.0, 0.4, 1.0) < thresh)
                    .map(|(sid, _)| *sid)
            })
            .collect();

        for s in self.species_table.values_mut() {
            s.size = 0;
        }
        let mut unmatched: Vec<usize> = Vec::new();
        for (idx, matched) in matches.into_iter().enumerate() {
            if let Some(sid) = matched {
                self.agents[idx].species = sid;
                self.species_table.get_mut(&sid).unwrap().size += 1;
            } else {
                unmatched.push(idx);
            }
        }
        self.species_table.retain(|_, s| s.size > 0);

        let mut uuid = self.species_table.keys().max().unwrap_or(&0) + 1;
        while !unmatched.is_empty() {
            let leader_idx = unmatched.swap_remove(0);
            let leader = self.agents[leader_idx].clone();
            let mut sp = Species::new(leader.fitness);
            sp.size = 1;
            self.agents[leader_idx].species = uuid;

            let mut i = 0;
            while i < unmatched.len() {
                let cand_idx = unmatched[i];
                if leader.compare(&self.agents[cand_idx], 1.0, 1.0, 0.4, 1.0) < thresh {
                    self.agents[cand_idx].species = uuid;
                    sp.size += 1;
                    unmatched.swap_remove(i);
                } else {
                    i += 1;
                }
            }
            self.species_table.insert(uuid, sp);
            uuid += 1;
        }

        let diff = 1.0 - (self.species_table.len() as f32) / (self.species_amount.max(1) as f32);
        self.species_threshold = (self.species_threshold - diff.clamp(-2.0, 2.0) * 0.5).clamp(0.05, 20.0);
    }

    /// Creates new agent generation with species elitism, parsimony pressure, stagnation handling,
    /// and exact population-size preservation.
    pub fn next_gen(&mut self) {
        if self.agents.is_empty() || self.size == 0 {
            return;
        }

        // Reconcile species table in case speciate() wasn't called yet or agents have unknown species IDs
        for s in self.species_table.values_mut() {
            s.fitness = 0.0;
            s.size = 0;
            s.offspring = 0;
        }
        let mut next_sid = self.species_table.keys().max().unwrap_or(&0) + 1;
        for a in &mut self.agents {
            if !self.species_table.contains_key(&a.species) {
                a.species = next_sid;
                self.species_table.insert(next_sid, Species::new(a.fitness));
                self.species_table.get_mut(&next_sid).unwrap().fitness = 0.0;
                next_sid += 1;
            }
        }

        let mut max_per_species: FxHashMap<usize, f32> = FxHashMap::default();
        let mut adj_sum_per_species: FxHashMap<usize, f32> = FxHashMap::default();
        let mut top_species = 0usize;
        let mut top_fitness = f32::NEG_INFINITY;

        for a in &self.agents {
            let f = sanitize_fitness(a.fitness);
            let s = self.species_table.get_mut(&a.species).unwrap();
            s.size += 1;
            s.fitness += f;

            let max_entry = max_per_species.entry(a.species).or_insert(f32::NEG_INFINITY);
            if f > *max_entry {
                *max_entry = f;
            }
            if f > top_fitness {
                top_fitness = f;
                top_species = a.species;
            }

            let adj = f.max(0.0) / (1.0 + 0.002 * a.connections.len() as f32);
            *adj_sum_per_species.entry(a.species).or_insert(0.0) += adj;
        }
        self.species_table.retain(|_, s| s.size > 0);

        let mut species_ids: Vec<usize> = self.species_table.keys().copied().collect();
        species_ids.sort_unstable();

        let mut species_shares: Vec<(usize, f32)> = Vec::with_capacity(species_ids.len());
        for &sid in &species_ids {
            let s = self.species_table.get_mut(&sid).unwrap();
            s.fitness /= s.size.max(1) as f32;
            s.history_fitness.push_front(s.fitness);
            s.history_fitness.pop_back();

            let cur_max = max_per_species.get(&sid).copied().unwrap_or(0.0);
            if cur_max > s.best_fitness + 1e-4 {
                s.best_fitness = cur_max;
                s.stagnant_gens = 0;
            } else {
                s.stagnant_gens += 1;
            }

            let mean_adj = adj_sum_per_species.get(&sid).copied().unwrap_or(0.0) / s.size.max(1) as f32;
            let mut share = mean_adj * (s.size as f32);
            if s.stagnant_gens > 15 && sid != top_species {
                share *= 0.15;
            }
            species_shares.push((sid, share.max(0.0)));
        }

        // Exact largest-remainder apportionment so sum(offspring) == self.size
        let total_share: f32 = species_shares.iter().map(|(_, sh)| *sh).sum();
        let n_species = species_shares.len();
        let mut remainders: Vec<(usize, f32)> = Vec::with_capacity(n_species);
        let mut assigned_total = 0usize;

        for &(sid, share) in &species_shares {
            let exact = if total_share > 1e-9 {
                (share / total_share) * (self.size as f32)
            } else {
                (self.size as f32) / (n_species as f32)
            };
            let base = exact.floor() as usize;
            self.species_table.get_mut(&sid).unwrap().offspring = base;
            assigned_total += base;
            remainders.push((sid, exact - (base as f32)));
        }

        remainders.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut left = self.size.saturating_sub(assigned_total);
        let mut idx = 0usize;
        while left > 0 && !remainders.is_empty() {
            let sid = remainders[idx % remainders.len()].0;
            self.species_table.get_mut(&sid).unwrap().offspring += 1;
            left -= 1;
            idx += 1;
        }

        let old_agents = &self.agents;
        let new_agents: Vec<NN> = species_ids
            .par_iter()
            .flat_map(|&uuid| {
                let species = &self.species_table[&uuid];
                if species.offspring == 0 {
                    return Vec::new();
                }

                let mut idxs: Vec<usize> = Vec::with_capacity(species.size);
                let mut fs: Vec<f32> = Vec::with_capacity(species.size);
                let mut best_idx = None;
                let mut best_fit = f32::NEG_INFINITY;

                for (ai, a) in old_agents.iter().enumerate() {
                    if a.species == uuid {
                        let f = sanitize_fitness(a.fitness);
                        if f > best_fit {
                            best_fit = f;
                            best_idx = Some(ai);
                        }
                        idxs.push(ai);
                        fs.push(f.max(0.0) + 1e-4);
                    }
                }

                if idxs.is_empty() {
                    return Vec::new();
                }

                let mut out: Vec<NN> = Vec::with_capacity(species.offspring);
                let mut remaining = species.offspring;

                // Champion elitism for sufficiently large species
                if species.size >= 3 && remaining >= 2 {
                    if let Some(bi) = best_idx {
                        let mut elite = old_agents[bi].clone();
                        elite.reset_state();
                        elite.active = true;
                        elite.fitness = 0.0;
                        elite.elite_shield = true;
                        out.push(elite);
                        remaining -= 1;
                    }
                }

                let mut rng = rand::rng();
                let dist = WeightedIndex::new(&fs).unwrap();
                for _ in 0..remaining {
                    let idx0 = idxs[dist.sample(&mut rng)];
                    let idx1 = idxs[dist.sample(&mut rng)];
                    let mut child = old_agents[idx0].crossover(&old_agents[idx1]);
                    child.active = true;
                    child.fitness = 0.0;
                    out.push(child);
                }
                out
            })
            .collect();

        self.agents = new_agents;
    }

    /// Forwards inputs to all active agents.
    pub fn forward(&mut self, inputs: &[Vec<f32>]) {
        self.agents
            .par_iter_mut()
            .zip_eq(inputs.par_iter())
            .with_min_len(64)
            .for_each(|(a, i)| {
                if a.active {
                    a.process_network(i);
                }
            });
    }

    /// Forwards a packed flat buffer of `[agent_0_inputs..., agent_1_inputs..., ...]` to all active agents.
    pub fn forward_flat(&mut self, inputs: &[f32], input_stride: usize) {
        self.agents
            .par_iter_mut()
            .enumerate()
            .with_min_len(64)
            .for_each(|(idx, a)| {
                if a.active {
                    let start = idx * input_stride;
                    a.process_network(&inputs[start..start + input_stride]);
                }
            });
    }

    /// Gets output node values of a single agent.
    pub fn get_outputs(&self, id: usize) -> &Vec<f32> {
        self.agents[id].get_outputs()
    }

    /// Enables or disables structural pruning across all agents.
    pub fn set_pruning(&mut self, enabled: bool, ratio: f32) {
        self.agents
            .par_iter_mut()
            .for_each(|a| a.set_pruning(enabled, ratio));
    }

    /// Enables or disables neuromodulated plasticity across all agents.
    pub fn set_plasticity(&mut self, enabled: bool) {
        self.agents
            .par_iter_mut()
            .for_each(|a| a.set_plasticity(enabled));
    }

    /// Resets runtime state (node values, traces, fast-weights) across all agents.
    pub fn reset_states(&mut self) {
        self.agents.par_iter_mut().for_each(|a| a.reset_state());
    }
}

impl fmt::Debug for NeatIntermittent {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut l = "<<<Neat Handler>>>\n".to_string();
        for a in &self.agents {
            l += &format!("{:?}\n", *a);
        }
        if let Some(a) = self.agents.first() {
            l += &format!(
                "innov_id: {}\n",
                self.innov_id.saturating_sub(a.size.0 + a.size.1 + 1)
            );
        }
        l += &format!("s_threshold: {}", self.species_threshold);
        write!(fmt, "{}", l)
    }
}
