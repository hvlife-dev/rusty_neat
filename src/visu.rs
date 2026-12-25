use crate::NN;
use resvg::{tiny_skia, usvg};
use std::{fmt::Write, fs, sync::OnceLock};

fn cached_font_resolver() -> &'static usvg::FontdbResolver {
    static FONT_RESOLVER: OnceLock<usvg::FontdbResolver> = OnceLock::new();
    FONT_RESOLVER.get_or_init(usvg::FontdbResolver::system)
}

/// Included in optional feature `"visu"`.
/// Takes reference to neural network and optional path to save it.
/// If path is None, function skips saving to file,
/// otherwise image format is derived from path extension (`svg`, `png`, `jpg`).
pub fn visu(nn: &NN, save_path: Option<&str>) -> String {
    let graph = nn.build_visual_graph(16);
    let w = ((graph.layer_count.max(2) + 1) * 115) as f32;
    let body_h = ((graph.max_layer_size.max(3) + 1) * 76) as f32;
    let legend_h = 36.0f32;
    let h = body_h + legend_h;

    let to_px = |p: (f32, f32)| -> (f32, f32) { (p.0 * w, p.1 * body_h) };

    let mut svg = String::with_capacity(8192);
    let _ = writeln!(
        svg,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" viewBox="0 0 {} {}">"#,
        w as u32, h as u32, w as u32, h as u32
    );
    let bg_hex = graph.bg.to_hex();
    let _ = writeln!(
        svg,
        r#"<rect x="0" y="0" width="{}" height="{}" fill="{bg_hex}"/>"#,
        w as u32, h as u32
    );

    // 1. Quadratic Bezier edges and self-loops
    for curve in &graph.curves {
        let (fx, fy) = to_px(curve.p0);
        let (cx, cy) = to_px(curve.ctrl);
        let (tx, ty) = to_px(curve.p1);
        let stroke = curve.color.to_hex();
        let opacity = curve.color.alpha_f32();
        let width = curve.width;
        let dash = if curve.dashed { r#" stroke-dasharray="6,3""# } else { "" };
        let _ = writeln!(
            svg,
            r#"<path d="M {fx:.1} {fy:.1} Q {cx:.1} {cy:.1} {tx:.1} {ty:.1}" fill="none" stroke="{stroke}" stroke-width="{width:.2}" stroke-opacity="{opacity:.2}" stroke-linecap="round"{dash}/>"#
        );
    }
    for sl in &graph.self_loops {
        let (fx, fy) = to_px(sl.node_pos);
        let stroke = sl.color.to_hex();
        let opacity = sl.color.alpha_f32();
        let width = sl.width;
        let dash = if sl.dashed { r#" stroke-dasharray="4,2""# } else { "" };
        let _ = writeln!(
            svg,
            r#"<circle cx="{fx:.1}" cy="{:.1}" r="13.0" fill="none" stroke="{stroke}" stroke-width="{width:.2}" stroke-opacity="{opacity:.2}"{dash}/>"#,
            fy - 18.0
        );
    }

    // 2. Control links (memory latch, connection gater, neuromodulator)
    for link in &graph.control_links {
        let (fx, fy) = to_px(link.from);
        let (tx, ty) = to_px(link.to);
        let stroke = link.color.to_hex();
        let opacity = link.color.alpha_f32();
        let _ = writeln!(
            svg,
            r#"<line x1="{fx:.1}" y1="{fy:.1}" x2="{tx:.1}" y2="{ty:.1}" stroke="{stroke}" stroke-width="1.2" stroke-dasharray="3,3" stroke-opacity="{opacity:.2}"/>"#
        );
        if link.dot_radius > 0.0 {
            let _ = writeln!(
                svg,
                r#"<circle cx="{tx:.1}" cy="{ty:.1}" r="{:.1}" fill="{stroke}"/>"#,
                link.dot_radius
            );
        }
    }

    // 3. Nodes with memory/latch rings, live activation tint, key & activation short name
    for node in &graph.nodes {
        let (nx, ny) = to_px(node.pos);
        if let Some((rw, col)) = node.latch_ring {
            let hex = col.to_hex();
            let _ = writeln!(
                svg,
                r#"<circle cx="{nx:.1}" cy="{ny:.1}" r="22.0" fill="none" stroke="{hex}" stroke-width="{rw:.2}"/>"#
            );
        }
        if let Some((rw, col)) = node.leaky_ring {
            let hex = col.to_hex();
            let _ = writeln!(
                svg,
                r#"<circle cx="{nx:.1}" cy="{ny:.1}" r="19.0" fill="none" stroke="{hex}" stroke-width="{rw:.2}"/>"#
            );
        }

        let fill = node.fill.to_hex();
        let border = node.border.to_hex();
        let _ = writeln!(
            svg,
            r#"<circle cx="{nx:.1}" cy="{ny:.1}" r="15.0" fill="{fill}" stroke="{border}" stroke-width="1.0"/>"#
        );
        let _ = writeln!(
            svg,
            r##"<text x="{nx:.1}" y="{:.1}" fill="#ffffff" font-family="FiraCode Nerd Font Mono" font-size="11" text-anchor="middle">{}</text>"##,
            ny + 3.5,
            node.label
        );
        if let Some(sub) = node.sublabel {
            let _ = writeln!(
                svg,
                r##"<text x="{nx:.1}" y="{:.1}" fill="#a8aab8" font-family="FiraCode Nerd Font Mono" font-size="9" text-anchor="middle">{sub}</text>"##,
                ny + 28.0
            );
        }
    }

    // 4. Compact bottom legend
    let ly = body_h + 18.0;
    let lbg = graph.legend_bg.to_hex();
    let _ = writeln!(
        svg,
        r#"<rect x="0" y="{body_h:.1}" width="{w:.1}" height="{legend_h:.1}" fill="{lbg}"/>"#
    );
    let step = (w - 24.0) / graph.legend.len() as f32;
    for (idx, (col, lbl)) in graph.legend.iter().enumerate() {
        let ix = 16.0 + idx as f32 * step;
        let hex = col.to_hex();
        let _ = writeln!(
            svg,
            r#"<circle cx="{ix:.1}" cy="{:.1}" r="4.5" fill="{hex}"/>"#,
            ly - 3.0
        );
        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{ly:.1}" fill="#cfd2dc" font-family="FiraCode Nerd Font Mono" font-size="11">{lbl}</text>"##,
            ix + 9.0
        );
    }

    let _ = writeln!(svg, "</svg>");

    let mut options = usvg::Options::default();
    options.font_family = "FiraCode Nerd Font Mono".to_string();
    let resolvers = usvg::Resolvers {
        font: cached_font_resolver(),
        ..Default::default()
    };

    let tree = usvg::Tree::from_str(&svg, &options, &resolvers).unwrap();
    let out = tree.to_string(&usvg::WriteOptions::default());

    if let Some(path) = save_path {
        if path.ends_with(".svg") {
            fs::write(path, &out).unwrap();
        } else if path.ends_with(".png") || path.ends_with(".jpg") || path.ends_with(".jpeg") {
            let size = tree.size().to_int_size();
            let mut pixmap = tiny_skia::Pixmap::new(size.width(), size.height()).unwrap();
            resvg::render(&tree, tiny_skia::Transform::default(), &mut pixmap.as_mut());
            if path.ends_with(".png") {
                pixmap.save_png(path).unwrap();
            } else {
                // Convert premultiplied RGBA8 to straight RGB8 for JPEG output
                let data = pixmap.data();
                let mut rgb = Vec::with_capacity((size.width() * size.height() * 3) as usize);
                for px in data.chunks_exact(4) {
                    let a = px[3];
                    if a == 0 {
                        rgb.extend_from_slice(&[0, 0, 0]);
                    } else if a == 255 {
                        rgb.extend_from_slice(&px[0..3]);
                    } else {
                        let inv = 255.0 / (a as f32);
                        rgb.push(((px[0] as f32) * inv).min(255.0) as u8);
                        rgb.push(((px[1] as f32) * inv).min(255.0) as u8);
                        rgb.push(((px[2] as f32) * inv).min(255.0) as u8);
                    }
                }
                image::save_buffer(
                    path,
                    &rgb,
                    size.width(),
                    size.height(),
                    image::ExtendedColorType::Rgb8,
                )
                .unwrap();
            }
        } else {
            panic!("Wrong extension: expected .svg, .png, or .jpg")
        }
    }
    out
}
