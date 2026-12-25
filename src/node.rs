use rand::seq::IndexedRandom;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Activation function used after collecting node's inputs.
#[derive(Eq, PartialOrd, Ord, Copy, Clone, Serialize, Deserialize, PartialEq)]
pub enum ActFunc {
    Sigmoid,
    SigmoidBipolar,
    HyperbolicTangent,
    HardHyperbolicTangent,
    Softsign,
    GaussianBump,
    Sinusoid,
    ReLU,
    LeakyReLU,
    SELU,
    Identity,
    BentIdentity,
    Inverse,
    BinaryStep,
    Bipolar,
    None,
}

impl ActFunc {
    pub fn random(list: &[Self]) -> Self {
        if list.is_empty() {
            return Self::HyperbolicTangent;
        }
        let mut rng = rand::rng();
        *list.choose(&mut rng).unwrap()
    }

    pub fn short_name(&self) -> &'static str {
        match self {
            Self::Sigmoid => "sig",
            Self::SigmoidBipolar => "sigb",
            Self::HyperbolicTangent => "tanh",
            Self::HardHyperbolicTangent => "htnh",
            Self::Softsign => "soft",
            Self::GaussianBump => "gaus",
            Self::Sinusoid => "sin",
            Self::ReLU => "relu",
            Self::LeakyReLU => "lrel",
            Self::SELU => "selu",
            Self::Identity => "id",
            Self::BentIdentity => "bid",
            Self::Inverse => "inv",
            Self::BinaryStep => "step",
            Self::Bipolar => "bip",
            Self::None => "in",
        }
    }

    #[inline(always)]
    pub fn run(&self, x: f32, value: f32) -> f32 {
        match self {
            Self::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            Self::SigmoidBipolar => (2.0 / (1.0 + (-x).exp())) - 1.0,
            Self::HyperbolicTangent => x.tanh(),
            Self::HardHyperbolicTangent => x.clamp(-1.0, 1.0),
            Self::Softsign => x / (1.0 + x.abs()),
            Self::GaussianBump => (-x * x / 2.0).exp(),
            Self::Sinusoid => x.sin(),
            Self::ReLU => x.max(0.0),
            Self::LeakyReLU => {
                const ALPHA: f32 = 0.01;
                if x > 0.0 { x } else { ALPHA * x }
            }
            Self::SELU => {
                const ALPHA: f32 = 1.67326324235;
                const SCALE: f32 = 1.05070098735;
                if x > 0.0 {
                    SCALE * x
                } else {
                    SCALE * ALPHA * (x.exp() - 1.0)
                }
            }
            Self::Identity => x,
            Self::BentIdentity => {
                if x > 0.0 {
                    x
                } else {
                    x / 5.0
                }
            }
            Self::Inverse => -x,
            Self::BinaryStep => {
                if x < 0.0 {
                    0.0
                } else {
                    1.0
                }
            }
            Self::Bipolar => {
                if x < 0.0 {
                    -1.0
                } else {
                    1.0
                }
            }
            Self::None => value + x, // for inputs
        }
    }
}

impl fmt::Debug for ActFunc {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut l = "*".to_string();
        l += match self {
            Self::Sigmoid => "Sigmoid",
            Self::SigmoidBipolar => "SigBi  ",
            Self::HyperbolicTangent => "Tanh   ",
            Self::HardHyperbolicTangent => "HTanh  ",
            Self::Softsign => "Softsn ",
            Self::GaussianBump => "Gauss  ",
            Self::Sinusoid => "Sin    ",
            Self::ReLU => "ReLU   ",
            Self::LeakyReLU => "LReLU  ",
            Self::SELU => "SELU   ",
            Self::Identity => "Ident  ",
            Self::BentIdentity => "BIdent ",
            Self::Inverse => "Inverse",
            Self::BinaryStep => "Binary ",
            Self::Bipolar => "Bipolar",
            Self::None => "None   ",
        };
        write!(f, "{}", l)
    }
}

/// Node's genre.
#[derive(Eq, PartialOrd, Ord, Debug, Copy, Clone, Serialize, Deserialize, PartialEq)]
pub enum Genre {
    Hidden,
    Input,
    Output,
}

/// Node's key, first field is derived from splitted connection innovation number.
/// Second field is there in case connection was splitted more than one time.
#[derive(PartialOrd, Ord, Copy, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct NodeKey {
    pub sconn: usize,
    pub dup: usize,
}

impl fmt::Debug for NodeKey {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:>4}:{}", self.sconn, self.dup)
    }
}

impl fmt::Display for NodeKey {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}:{} ", self.sconn, self.dup)
    }
}

impl NodeKey {
    pub fn new(sconn: usize, dup: usize) -> Self {
        Self { sconn, dup }
    }
}

fn default_alpha() -> f32 {
    1.0
}

/// Struct representing network's node.
#[derive(PartialEq, Clone, Serialize, Deserialize)]
pub struct Node {
    /// Node's output
    #[serde(default)]
    pub value: f32,
    /// Output used for gating, it's sharp sigmoid (low computation cost)
    #[serde(default)]
    pub value_gate: f32,
    /// Value used for recurrent connections
    #[serde(default)]
    pub value_old: f32,
    /// Hidden, Input, or Output
    pub genre: Genre,
    pub act_func: ActFunc,
    /// Per-node update / leak rate in [0.001, 1.0].
    /// 1.0 = standard instantaneous update; smaller values give longer leaky integration.
    #[serde(default = "default_alpha")]
    pub alpha: f32,
    /// Optional GRU-lite update gate node.
    /// Effective update rate becomes `alpha * gater.value_gate`. When gate == 0, state is latched with zero decay.
    #[serde(default)]
    pub mem_gater: Option<NodeKey>,
}

impl Node {
    pub fn new(genre: Genre, af: &ActFunc) -> Self {
        Self::new_with_alpha(genre, af, 1.0)
    }

    pub fn new_with_alpha(genre: Genre, af: &ActFunc, alpha: f32) -> Self {
        // input nodes don't have activation functions
        let af_c = if genre == Genre::Input {
            ActFunc::None
        } else {
            *af
        };

        Self {
            value: 0.0,
            value_gate: 0.0,
            value_old: 0.0,
            genre,
            act_func: af_c,
            alpha: alpha.clamp(0.001, 1.0),
            mem_gater: None,
        }
    }
}

impl Default for Node {
    fn default() -> Self {
        Self::new(Genre::Hidden, &ActFunc::HyperbolicTangent)
    }
}

impl fmt::Debug for Node {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut l = String::new();
        l += match self.genre {
            Genre::Input => " I",
            Genre::Hidden => " H",
            Genre::Output => " O",
        };
        l += &format!("( {:>+.3} ){:?} | G( {:>+.3} )", self.value, self.act_func, self.value_gate);
        if (self.alpha - 1.0).abs() > 1e-4 {
            l += &format!(" | a={:.3}", self.alpha);
        }
        if let Some(mg) = self.mem_gater {
            l += &format!(" | MG({:?})", mg);
        }
        write!(fmt, "{}", l)
    }
}
