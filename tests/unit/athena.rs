use rheo::athena::AthinputValue;
use rheo::athena::{Athinput, Hst, Tab, Vtk};

#[test]
fn parses_blocks_comments_and_types() {
    let text = "\
<comment>
problem = disk infall

<mesh>
nx1 = 64 # radial zones
x1min = 0.5
x1max = 5.0
x1rat = 1.02
ix1_bc = outflow

<time>
tlim = 100.0
";
    let inp = Athinput::parse(text).unwrap();
    assert_eq!(inp.get_str("comment", "problem"), Some("disk infall"));
    assert_eq!(inp.get_usize("mesh", "nx1"), Some(64));
    assert!((inp.get_f64("mesh", "x1min").unwrap() - 0.5).abs() < 1e-15);
    assert_eq!(
        inp.get("mesh", "ix1_bc"),
        Some(&AthinputValue::Text("outflow".to_string()))
    );
    assert!((inp.get_f64("time", "tlim").unwrap() - 100.0).abs() < 1e-15);
}

#[test]
fn prunes_overlapping_restart_branches() {
    let text = "\
# Athena++ history data
# [1]=time  [2]=dt  [3]=mass
0.0 0.1 1.0
1.0 0.1 1.1
2.0 0.1 1.2
1.0 0.1 1.15
2.0 0.1 1.25
3.0 0.1 1.35
";
    let hst = Hst::parse(text, true).unwrap();
    assert_eq!(hst.len(), 4);
    let t = hst.time().unwrap();
    let m = hst.get("mass").unwrap();
    assert!((t[1] - 1.0).abs() < 1e-15);
    assert!((m[1] - 1.15).abs() < 1e-15);
    assert!((m[3] - 1.35).abs() < 1e-15);

    let raw = Hst::parse(text, false).unwrap();
    assert_eq!(raw.len(), 6);
}

#[test]
fn parses_2d_tab_file() {
    let text = "\
# Athena++ data at time=1.25  cycle=10  variables=prim
# i x1v j x2v rho press
0 0.5 0 0.25 1.0 2.0
1 1.5 0 0.25 1.1 2.1
0 0.5 1 0.75 1.2 2.2
1 1.5 1 0.75 1.3 2.3
";
    let tab = Tab::parse(text).unwrap();
    assert!((tab.time - 1.25).abs() < 1e-15);
    assert_eq!(tab.cycle, 10);
    assert_eq!(tab.dimensions, 2);
    let rho = tab.get("rho").unwrap();
    assert_eq!(rho.dim(), (1, 2, 2));
    assert!((rho[[0, 1, 0]] - 1.2).abs() < 1e-15);
    assert!((rho[[0, 1, 1]] - 1.3).abs() < 1e-15);
}

#[test]
fn parses_binary_rectilinear_vtk() {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"# vtk DataFile Version 2.0\n");
    buf.extend_from_slice(b"# Athena++ data at time=2.500000e+00\n");
    buf.extend_from_slice(b"BINARY\n");
    buf.extend_from_slice(b"DATASET RECTILINEAR_GRID\n");
    buf.extend_from_slice(b"DIMENSIONS 3 2 2\n");

    buf.extend_from_slice(b"X_COORDINATES 3 float\n");
    for v in [0.0f32, 1.0, 2.0] {
        buf.extend_from_slice(&v.to_be_bytes());
    }
    buf.push(b'\n');

    buf.extend_from_slice(b"Y_COORDINATES 2 float\n");
    for v in [0.0f32, 1.0] {
        buf.extend_from_slice(&v.to_be_bytes());
    }
    buf.push(b'\n');

    buf.extend_from_slice(b"Z_COORDINATES 2 float\n");
    for v in [0.0f32, 1.0] {
        buf.extend_from_slice(&v.to_be_bytes());
    }
    buf.push(b'\n');

    buf.extend_from_slice(b"CELL_DATA 2\n");
    buf.extend_from_slice(b"SCALARS rho float\nLOOKUP_TABLE default\n");
    for v in [1.5f32, 2.5] {
        buf.extend_from_slice(&v.to_be_bytes());
    }
    buf.push(b'\n');

    buf.extend_from_slice(b"VECTORS vel float\n");
    for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
        buf.extend_from_slice(&v.to_be_bytes());
    }
    buf.push(b'\n');

    let vtk = Vtk::parse(&buf).unwrap();
    assert!((vtk.time.unwrap() - 2.5).abs() < 1e-12);
    assert_eq!(vtk.shape(), (2, 1, 1));
    assert!((vtk.scalars["rho"][[0, 0, 1]] - 2.5).abs() < 1e-6);
    assert!((vtk.vectors["vel"][2][[0, 0, 1]] - 6.0).abs() < 1e-6);
}
