use crate::NodeKey;
use rand::prelude::*;
use serde::{Deserialize, Serialize};
use std::fmt;

fn default_plasticity_decay() -> f32 {
    0.01
}

/// Struct representing network's gene, eg. connection between two nodes.
/// It can be recurrent, gated, and/or have neuromodulated Hebbian plasticity.
#[derive(PartialEq, PartialOrd, Clone, Serialize, Deserialize)]
pub struct Connection {
    /// Key of source node
    pub from: NodeKey,
    /// Key of destination node
    pub to: NodeKey,
    pub weight: f32,
    pub active: bool,
    /// Uses node's old value as input
    pub recurrent: bool,
    /// Connection is attenuated according to chosen node's gate value
    pub gater: Option<NodeKey>,
    /// Hebbian fast-weight learning rate in [-1.0, 1.0]; 0.0 disables plasticity on this edge.
    #[serde(default)]
    pub plasticity: f32,
    /// Fast-weight decay factor in [0.0005, 0.2] per tick.
    #[serde(default = "default_plasticity_decay")]
    pub plasticity_decay: f32,
    /// Optional bipolar neuromodulator node whose value in [-1, 1] gates Hebbian updates.
    #[serde(default)]
    pub modulator: Option<NodeKey>,
}

impl Connection {
    pub fn new(from: NodeKey, to: NodeKey, recurrent: bool) -> Self {
        let mut rng = rand::rng();
        Self {
            from,
            to,
            weight: rng.random_range(-5.0..=5.0),
            active: true,
            recurrent,
            gater: None,
            plasticity: 0.0,
            plasticity_decay: 0.01,
            modulator: None,
        }
    }

    pub fn assign_weight(&mut self, weight: f32) {
        self.weight = weight.clamp(-9.9, 9.9);
    }
}

impl fmt::Debug for Connection {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut l = String::new();
        l += &format!("( {:?} - {:?} )*{:>+7.3}\t :{}", self.from, self.to, self.weight, self.active);
        match &self.gater {
            Some(g) => l += &format!("\t|{:?}", g),
            None => l += "\t|------",
        }
        if self.recurrent {
            l += " R";
        }
        if self.plasticity.abs() > 1e-6 {
            l += &format!(" P({:+.3},d={:.4})", self.plasticity, self.plasticity_decay);
            if let Some(m) = &self.modulator {
                l += &format!(" M({:?})", m);
            }
        }
        write!(fmt, "{}", l)
    }
}
