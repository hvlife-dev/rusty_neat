use crate::{Genre, NN, NodeKey, node::ActFunc};
use std::collections::HashMap;

/// Simple RGBA color used across SVG export and immediate-mode UI painters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RgbaColor(pub u8, pub u8, pub u8, pub u8);

impl RgbaColor {
    #[inline]
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self(r, g, b, 255)
    }

    #[inline]
    pub fn to_hex(self) -> String {
        format!("#{:02x}{:02x}{:02x}", self.0, self.1, self.2)
    }

    #[inline]
    pub fn alpha_f32(self) -> f32 {
        self.3 as f32 / 255.0
    }
}

/// Positioned node ready for 2D UI or SVG rendering.
#[derive(Clone, Debug)]
pub struct LayoutNode {
    pub key: NodeKey,
    pub x: f32,
    pub y: f32,
    pub layer: usize,
    pub genre: Genre,
    pub act_func: ActFunc,
    pub value: f32,
    pub value_gate: f32,
    pub alpha: f32,
    pub mem_gater: Option<(NodeKey, (f32, f32))>,
    pub label: String,
}

/// Positioned connection edge with quadratic Bezier control point and modulation links.
#[derive(Clone, Debug)]
pub struct LayoutEdge {
    pub id: usize,
    pub from: NodeKey,
    pub to: NodeKey,
    pub from_pos: (f32, f32),
    pub to_pos: (f32, f32),
    pub ctrl_pos: (f32, f32),
    pub is_self_loop: bool,
    pub weight: f32,
    pub fast_weight: f32,
    pub live_signal: f32,
    pub recurrent: bool,
    pub plasticity: f32,
    pub gater: Option<(NodeKey, (f32, f32))>,
    pub modulator: Option<(NodeKey, (f32, f32))>,
}

/// Normalized `[0.0 .. 1.0]` layout of a network's topology and live activations.
#[derive(Clone, Debug, Default)]
pub struct NetworkLayout {
    pub nodes: Vec<LayoutNode>,
    pub edges: Vec<LayoutEdge>,
    pub layer_count: usize,
    pub max_layer_size: usize,
}

/// Semantic kind of a control link (latch, connection gater, or Hebbian modulator).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlKind {
    MemLatch,
    ConnGate,
    Modulator,
}

/// Sampled quadratic Bezier curve ready for direct rendering in SVG or UI painters.
#[derive(Clone, Debug)]
pub struct BezierCurve {
    pub edge_id: usize,
    pub from: NodeKey,
    pub to: NodeKey,
    pub p0: (f32, f32),
    pub ctrl: (f32, f32),
    pub p1: (f32, f32),
    pub points: Vec<(f32, f32)>,
    pub width: f32,
    pub color: RgbaColor,
    pub dashed: bool,
}

/// Self-loop arc perched above a node.
#[derive(Clone, Debug)]
pub struct SelfLoopArc {
    pub edge_id: usize,
    pub from: NodeKey,
    pub to: NodeKey,
    pub node_pos: (f32, f32),
    pub width: f32,
    pub color: RgbaColor,
    pub dashed: bool,
}

/// Modulation / memory-latch control link from a source node to a target node or edge midpoint.
#[derive(Clone, Debug)]
pub struct ControlLink {
    pub kind: ControlKind,
    pub from_key: NodeKey,
    pub target_node: Option<NodeKey>,
    pub target_edge: Option<usize>,
    pub from: (f32, f32),
    pub to: (f32, f32),
    pub color: RgbaColor,
    pub dot_radius: f32,
}

/// Styled node ready for rendering.
#[derive(Clone, Debug)]
pub struct VisualNode {
    pub key: NodeKey,
    pub pos: (f32, f32),
    pub genre: Genre,
    pub act_func: ActFunc,
    pub value: f32,
    pub value_gate: f32,
    pub alpha: f32,
    pub mem_gater: Option<NodeKey>,
    pub fill: RgbaColor,
    pub border: RgbaColor,
    pub leaky_ring: Option<(f32, RgbaColor)>,
    pub latch_ring: Option<(f32, RgbaColor)>,
    pub label: String,
    pub sublabel: Option<&'static str>,
}

/// Legend entries shared by SVG export and UI painters.
pub const VISUAL_LEGEND: &[(RgbaColor, &str)] = &[
    (RgbaColor(58, 214, 118, 255), "+FF"),
    (RgbaColor(240, 76, 76, 255), "-FF"),
    (RgbaColor(64, 148, 255, 255), "Rec"),
    (RgbaColor(188, 78, 245, 255), "Plastic"),
    (RgbaColor(0, 210, 255, 255), "Leaky"),
    (RgbaColor(255, 205, 40, 255), "Latch"),
    (RgbaColor(68, 226, 112, 255), "Gate"),
];

/// Complete themed Bezier scene graph shared across `visu`, `sectarii`, and `neat_race`.
#[derive(Clone, Debug)]
pub struct VisualGraph {
    pub bg: RgbaColor,
    pub legend_bg: RgbaColor,
    pub curves: Vec<BezierCurve>,
    pub self_loops: Vec<SelfLoopArc>,
    pub control_links: Vec<ControlLink>,
    pub nodes: Vec<VisualNode>,
    pub edges: Vec<LayoutEdge>,
    pub legend: &'static [(RgbaColor, &'static str)],
    pub layer_count: usize,
    pub max_layer_size: usize,
}

/// Splits a 2D line segment into dash sub-segments for immediate-mode painters.
pub fn chop_dashed_2d(p0: (f32, f32), p1: (f32, f32), dash: f32, gap: f32) -> Vec<[(f32, f32); 2]> {
    let dx = p1.0 - p0.0;
    let dy = p1.1 - p0.1;
    let len = (dx * dx + dy * dy).sqrt();
    if !len.is_finite() || len < 1.0 {
        return Vec::new();
    }
    let step = (dash + gap).max(1.0);
    let ux = dx / len;
    let uy = dy / len;
    let mut segs = Vec::with_capacity((len / step).ceil() as usize);
    let mut s = 0.0f32;
    while s < len {
        let e = (s + dash).min(len);
        segs.push([
            (p0.0 + ux * s, p0.1 + uy * s),
            (p0.0 + ux * e, p0.1 + uy * e),
        ]);
        s += step;
    }
    segs
}

/// Splits a 2D polyline into dashed segments for immediate-mode painters.
pub fn chop_polyline_dashed_2d(
    pts: &[(f32, f32)],
    dash: f32,
    gap: f32,
) -> Vec<[(f32, f32); 2]> {
    let mut out = Vec::new();
    for win in pts.windows(2) {
        let mid_dash = dash.max(2.0);
        let segs = chop_dashed_2d(win[0], win[1], mid_dash, gap);
        if segs.is_empty() {
            out.push([win[0], win[1]]);
        } else {
            out.extend(segs);
        }
    }
    out
}

impl NN {
    /// Computes a normalized `[0.0..1.0]` 2D layout of all layered nodes and active edges.
    pub fn compute_layout(&self) -> NetworkLayout {
        let non_empty_layers: Vec<&Vec<NodeKey>> = self
            .layer_order
            .iter()
            .filter(|l| !l.is_empty())
            .collect();
        let layer_count = non_empty_layers.len().max(1);
        let max_layer_size = non_empty_layers
            .iter()
            .map(|l| l.len())
            .max()
            .unwrap_or(1)
            .max(1);

        let mut pos_map: HashMap<NodeKey, ((f32, f32), usize)> =
            HashMap::with_capacity(self.nodes.len());

        let x_pad = 0.09f32;
        let x_span = 1.0 - 2.0 * x_pad;
        let y_pad = 0.09f32;
        let y_span = 1.0 - 2.0 * y_pad;

        for (lx, layer) in non_empty_layers.iter().enumerate() {
            let mut sorted = (*layer).clone();
            sorted.sort_unstable();
            let k = sorted.len();
            let x = if layer_count <= 1 {
                0.5
            } else {
                x_pad + x_span * (lx as f32 / (layer_count - 1) as f32)
            };

            for (iy, &key) in sorted.iter().enumerate() {
                let y = if k <= 1 {
                    0.5
                } else {
                    y_pad + y_span * ((iy as f32 + 0.5) / (k as f32))
                };
                pos_map.insert(key, ((x, y), lx));
            }
        }

        let mut layout_nodes = Vec::with_capacity(pos_map.len());
        for (lx, layer) in non_empty_layers.iter().enumerate() {
            let mut sorted = (*layer).clone();
            sorted.sort_unstable();
            for &key in &sorted {
                let Some(node) = self.get_node(&key) else {
                    continue;
                };
                let &((x, y), _) = pos_map.get(&key).unwrap();
                let val = self.node_value(&key).unwrap_or(node.value);
                let gate = self.node_gate(&key).unwrap_or(node.value_gate);
                let mem_gater = node
                    .mem_gater
                    .and_then(|mk| pos_map.get(&mk).map(|&(mp, _)| (mk, mp)));
                let label = if key == NodeKey::new(0, 0) {
                    "B".to_string()
                } else if key.dup == 0 {
                    format!("{}", key.sconn)
                } else {
                    format!("{}:{}", key.sconn, key.dup)
                };

                layout_nodes.push(LayoutNode {
                    key,
                    x,
                    y,
                    layer: lx,
                    genre: node.genre,
                    act_func: node.act_func,
                    value: val,
                    value_gate: gate,
                    alpha: node.alpha,
                    mem_gater,
                    label,
                });
            }
        }

        let mut layout_edges = Vec::new();
        for &(id, ref c) in &self.connections {
            if !c.active {
                continue;
            }
            let (Some(&(from_pos, from_layer)), Some(&(to_pos, to_layer))) =
                (pos_map.get(&c.from), pos_map.get(&c.to))
            else {
                continue;
            };

            let is_self_loop = c.from == c.to;
            let mid_x = 0.5 * (from_pos.0 + to_pos.0);
            let mid_y = 0.5 * (from_pos.1 + to_pos.1);

            let ctrl_pos = if is_self_loop {
                (from_pos.0, (from_pos.1 - 0.08).max(0.02))
            } else if to_layer <= from_layer {
                let dir = if c.from.sconn <= c.to.sconn { -1.0 } else { 1.0 };
                let dx = (from_pos.0 - to_pos.0).abs();
                let arc = (0.11 + 0.08 * dx).min(0.24);
                (mid_x, (mid_y + dir * arc).clamp(0.03, 0.97))
            } else if to_layer > from_layer + 1 {
                let span = (to_layer - from_layer - 1) as f32;
                let dir = if mid_y <= 0.5 { -1.0 } else { 1.0 };
                let arc = (0.06 * span).min(0.20);
                (mid_x, (mid_y + dir * arc).clamp(0.03, 0.97))
            } else {
                // Slight organic curve even for adjacent feedforward edges so parallel bundles separate cleanly
                let subtle = ((c.from.sconn as isize - c.to.sconn as isize) as f32 * 0.008)
                    .clamp(-0.035, 0.035);
                (mid_x, (mid_y + subtle).clamp(0.03, 0.97))
            };

            let fast_weight = if self.plasticity {
                self.conn_fast_weight(id)
            } else {
                0.0
            };
            let src_val = self.node_value(&c.from).unwrap_or(0.0);
            let gate_mul = c
                .gater
                .and_then(|gk| self.node_gate(&gk))
                .unwrap_or(1.0);
            let live_signal = src_val * (c.weight + fast_weight) * gate_mul;

            let gater = c
                .gater
                .and_then(|gk| pos_map.get(&gk).map(|&(gp, _)| (gk, gp)));
            let modulator = c
                .modulator
                .and_then(|mk| pos_map.get(&mk).map(|&(mp, _)| (mk, mp)));

            layout_edges.push(LayoutEdge {
                id,
                from: c.from,
                to: c.to,
                from_pos,
                to_pos,
                ctrl_pos,
                is_self_loop,
                weight: c.weight,
                fast_weight,
                live_signal,
                recurrent: c.recurrent,
                plasticity: c.plasticity,
                gater,
                modulator,
            });
        }

        NetworkLayout {
            nodes: layout_nodes,
            edges: layout_edges,
            layer_count,
            max_layer_size,
        }
    }

    /// Builds a complete themed Bezier `VisualGraph` ready for `visu` SVG export or UI painters.
    pub fn build_visual_graph(&self, bezier_segments: usize) -> VisualGraph {
        let layout = self.compute_layout();
        let segs = bezier_segments.max(8);

        let mut curves = Vec::with_capacity(layout.edges.len());
        let mut self_loops = Vec::new();
        let mut control_links = Vec::new();

        for node in &layout.nodes {
            if let Some((gk, gp)) = node.mem_gater {
                control_links.push(ControlLink {
                    kind: ControlKind::MemLatch,
                    from_key: gk,
                    target_node: Some(node.key),
                    target_edge: None,
                    from: gp,
                    to: (node.x, node.y),
                    color: RgbaColor(255, 205, 40, 205),
                    dot_radius: 0.0,
                });
            }
        }

        for edge in &layout.edges {
            let eff_w = edge.weight + edge.fast_weight;
            let width = (eff_w.abs() * 0.48 + 0.85).clamp(0.85, 4.4);
            let alpha = ((0.38
                + (eff_w.abs() / 6.0).min(0.45)
                + (edge.live_signal.abs() * 0.16).min(0.22))
            .clamp(0.38, 0.96)
                * 255.0) as u8;

            let color = if edge.plasticity.abs() >= crate::nn::PLASTICITY_EPS {
                RgbaColor(188, 78, 245, alpha)
            } else if edge.recurrent {
                if eff_w >= 0.0 {
                    RgbaColor(64, 148, 255, alpha)
                } else {
                    RgbaColor(126, 72, 232, alpha)
                }
            } else if eff_w >= 0.0 {
                RgbaColor(58, 214, 118, alpha)
            } else {
                RgbaColor(240, 76, 76, alpha)
            };

            if edge.is_self_loop {
                self_loops.push(SelfLoopArc {
                    edge_id: edge.id,
                    from: edge.from,
                    to: edge.to,
                    node_pos: edge.from_pos,
                    width,
                    color,
                    dashed: edge.recurrent,
                });
            } else {
                let p0 = edge.from_pos;
                let pc = edge.ctrl_pos;
                let p1 = edge.to_pos;
                let mut points = Vec::with_capacity(segs + 1);
                for s in 0..=segs {
                    let t = s as f32 / segs as f32;
                    let omt = 1.0 - t;
                    points.push((
                        omt * omt * p0.0 + 2.0 * omt * t * pc.0 + t * t * p1.0,
                        omt * omt * p0.1 + 2.0 * omt * t * pc.1 + t * t * p1.1,
                    ));
                }
                curves.push(BezierCurve {
                    edge_id: edge.id,
                    from: edge.from,
                    to: edge.to,
                    p0,
                    ctrl: pc,
                    p1,
                    points,
                    width,
                    color,
                    dashed: edge.recurrent,
                });
            }

            let mid = if edge.is_self_loop {
                (edge.from_pos.0, (edge.from_pos.1 - 0.055).max(0.02))
            } else {
                (
                    0.25 * edge.from_pos.0 + 0.5 * edge.ctrl_pos.0 + 0.25 * edge.to_pos.0,
                    0.25 * edge.from_pos.1 + 0.5 * edge.ctrl_pos.1 + 0.25 * edge.to_pos.1,
                )
            };

            if let Some((gk, gp)) = edge.gater {
                control_links.push(ControlLink {
                    kind: ControlKind::ConnGate,
                    from_key: gk,
                    target_node: None,
                    target_edge: Some(edge.id),
                    from: gp,
                    to: mid,
                    color: RgbaColor(68, 226, 112, 210),
                    dot_radius: 2.8,
                });
            }
            if let Some((mk, mp)) = edge.modulator {
                control_links.push(ControlLink {
                    kind: ControlKind::Modulator,
                    from_key: mk,
                    target_node: None,
                    target_edge: Some(edge.id),
                    from: mp,
                    to: mid,
                    color: RgbaColor(244, 92, 214, 210),
                    dot_radius: 2.6,
                });
            }
        }

        let mut nodes = Vec::with_capacity(layout.nodes.len());
        for n in layout.nodes {
            let mag = n.value.clamp(-1.0, 1.0);
            let fill = match n.genre {
                Genre::Input if n.key == NodeKey::new(0, 0) => RgbaColor::rgb(0, 180, 216),
                Genre::Input => {
                    let g = (135.0 + 90.0 * mag.abs()) as u8;
                    RgbaColor::rgb(32, g, 72)
                }
                Genre::Hidden => {
                    let r = (74.0 + (-mag).max(0.0) * 115.0) as u8;
                    let g = (74.0 + mag.max(0.0) * 115.0) as u8;
                    RgbaColor::rgb(r, g, 90)
                }
                Genre::Output => {
                    let r = (140.0 + mag.abs() * 90.0) as u8;
                    RgbaColor::rgb(r, 46, 50)
                }
            };
            let leaky_ring = if n.alpha < 0.99 {
                let ring_w = (1.4 + (1.0 - n.alpha) * 2.4).clamp(1.4, 3.8);
                Some((ring_w, RgbaColor::rgb(0, 210, 255)))
            } else {
                None
            };
            let latch_ring = if n.mem_gater.is_some() {
                Some((1.8, RgbaColor::rgb(255, 205, 40)))
            } else {
                None
            };
            let sublabel = if n.genre != Genre::Input {
                Some(n.act_func.short_name())
            } else {
                None
            };
            nodes.push(VisualNode {
                key: n.key,
                pos: (n.x, n.y),
                genre: n.genre,
                act_func: n.act_func,
                value: n.value,
                value_gate: n.value_gate,
                alpha: n.alpha,
                mem_gater: n.mem_gater.map(|(k, _)| k),
                fill,
                border: RgbaColor::rgb(218, 222, 232),
                leaky_ring,
                latch_ring,
                label: n.label,
                sublabel,
            });
        }

        VisualGraph {
            bg: RgbaColor::rgb(20, 21, 26),
            legend_bg: RgbaColor::rgb(14, 15, 19),
            curves,
            self_loops,
            control_links,
            nodes,
            edges: layout.edges,
            legend: VISUAL_LEGEND,
            layer_count: layout.layer_count,
            max_layer_size: layout.max_layer_size,
        }
    }
}
