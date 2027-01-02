use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use rheo::fargo3d::Precision;
use rheo::fargo3d::Simulation;
use rheo::fargo3d::par::Parameters;
use rheo::fargo3d::summary::Summary;
use rheo::units::CoordinateSystem;

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("rheo_fargo3d_{tag}_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_edges(path: &Path, n_active: usize, ngh: usize, step: f64) {
    let mut out = String::new();
    let total = n_active + 2 * ngh;
    for idx in 0..=total {
        let val = (idx as f64 - ngh as f64) * step;
        let _ = writeln!(out, "{val:.17e}");
    }
    fs::write(path, out).unwrap();
}

#[test]
fn parses_tabs_comments_and_types() {
    let sample = "\
# comment line
NX\t256
Ny    128 # inline comment
COORDINATES\tcartesian
DT\t3.38e11
PERIODICY\t1
PERIODICZ\tNo
";
    let params = Parameters::parse(sample).unwrap();
    assert_eq!(params.require_usize("nx").unwrap(), 256);
    assert_eq!(params.require_usize("NY").unwrap(), 128);
    assert_eq!(params.require_str("coordinates").unwrap(), "cartesian");
    assert!((params.require_f64("DT").unwrap() - 3.38e11).abs() < 1.0);
    assert_eq!(params.get_bool("periodicy").unwrap(), Some(true));
    assert_eq!(params.get_bool("periodicz").unwrap(), Some(false));
    assert_eq!(params.get("missing"), None);
}

#[test]
fn parses_maitrey_box_summary_excerpt() {
    let text = "\
==============================
COMPILATION OPTION SECTION:
==============================
-DBIGMEM -DCGS -DPARALLEL -DGPU -DNFLUIDS=1 -DX -DY -DZ -DCARTESIAN -DISOTHERMAL
Ghost layer sizes: NGHX=0\tNGHY=3\tNGHZ=3

==============================
OUTPUT SPECIFIC SECTION:
==============================
OUTPUT 80 at simulation time 2.704e+13 (2026-12-11 14:34:09)

==============================
PREPROCESSOR MACROS SECTION:
==============================
R0 = ((5.2*1.49597871e13)) = 7.77909e+13
G = (6.674e-8) = 6.674e-08
";
    let s = Summary::parse(text);
    assert_eq!(s.output_index, Some(80));
    assert!((s.time.unwrap() - 2.704e13).abs() < 1e7);
    assert!(s.is_cgs());
    assert!(s.is_isothermal());
    assert!(!s.is_float32());
    assert_eq!(s.flag_value("NFLUIDS"), Some("1"));
    assert_eq!(s.ghosts, Some([0, 3, 3]));
    assert!((s.macro_value("G").unwrap() - 6.674e-8).abs() < 1e-14);
}

#[test]
fn reads_synthetic_cgs_3d_simulation_with_ghosts() {
    let dir = temp_dir("cgs3d");
    let (nx, ny, nz) = (4, 3, 2);

    fs::write(
        dir.join("variables.par"),
        "COORDINATES\tcartesian\nNX\t4\nNY\t3\nNZ\t2\nDT\t10.0\nNINTERM\t2\nREALTYPE\tfloat64\n",
    )
    .unwrap();
    write_edges(&dir.join("domain_x.dat"), nx, 0, 1.0);
    write_edges(&dir.join("domain_y.dat"), ny, 3, 2.0);
    write_edges(&dir.join("domain_z.dat"), nz, 3, 3.0);

    fs::write(
        dir.join("summary80.dat"),
        "\
==============================
COMPILATION OPTION SECTION:
==============================
-DCGS -DCARTESIAN -DISOTHERMAL
Ghost layer sizes: NGHX=0\tNGHY=3\tNGHZ=3

==============================
OUTPUT SPECIFIC SECTION:
==============================
OUTPUT 80 at simulation time 1600.0 (2026-12-11 14:34:09)
",
    )
    .unwrap();

    let mut bytes = Vec::with_capacity(nx * ny * nz * 8);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let val = (100 * k + 10 * j + i) as f64;
                bytes.extend_from_slice(&val.to_le_bytes());
            }
        }
    }
    fs::write(dir.join("gasdens80.dat"), &bytes).unwrap();
    fs::write(dir.join("gasvx80.dat"), &bytes).unwrap();

    let sim = Simulation::open(&dir).unwrap();
    assert_eq!(sim.grid().coordinates, CoordinateSystem::Cartesian);
    assert_eq!(sim.grid().shape, (4, 3, 2));
    assert_eq!(sim.grid().ghosts, (0, 3, 3));
    assert_eq!(sim.precision(), Some(Precision::F64));
    assert!(sim.is_cgs());
    assert!(sim.is_isothermal());
    assert!(sim.default_unit_scale().is_some());
    assert_eq!(sim.snapshots(), &[80]);
    assert_eq!(sim.fields(), &["gasdens", "gasvx"]);

    assert_eq!(sim.grid().x_edges.len(), nx + 1);
    assert_eq!(sim.grid().y_edges.len(), ny + 1);
    assert_eq!(sim.grid().z_edges.len(), nz + 1);
    assert!((sim.grid().y_edges[0] - 0.0).abs() < 1e-15);
    assert!((sim.grid().y_edges[ny] - 6.0).abs() < 1e-15);
    assert!((sim.grid().z_centers()[1] - 4.5).abs() < 1e-15);

    let snap = sim.snapshot(80).unwrap();
    assert!((snap.time().unwrap() - 1600.0).abs() < 1e-12);
    let dens = snap.density().unwrap();
    assert_eq!(dens.dim(), (nz, ny, nx));
    assert!((dens[[1, 2, 3]] - 123.0).abs() < 1e-15);

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn infers_float32_without_realtype_and_handles_2d_without_domain_z() {
    let dir = temp_dir("f32_2d");
    let (nx, ny, nz) = (3, 2, 1);

    fs::write(
        dir.join("variables.par"),
        "COORDINATES\tcylindrical\nNX\t3\nNY\t2\nNZ\t1\nDT\t0.5\nNINTERM\t4\nZMIN\t-0.1\nZMAX\t0.1\n",
    )
    .unwrap();
    write_edges(&dir.join("domain_x.dat"), nx, 0, 1.0);
    write_edges(&dir.join("domain_y.dat"), ny, 3, 0.5);

    let mut bytes = Vec::with_capacity(nx * ny * nz * 4);
    for v in 0..(nx * ny * nz) {
        bytes.extend_from_slice(&(v as f32 + 0.25).to_le_bytes());
    }
    fs::write(dir.join("dust1dens5.dat"), &bytes).unwrap();

    let sim = Simulation::open(&dir).unwrap();
    assert_eq!(sim.grid().coordinates, CoordinateSystem::Cylindrical);
    assert_eq!(sim.precision(), None);
    assert_eq!(sim.snapshots(), &[5]);
    assert_eq!(sim.fields(), &["dust1dens"]);

    let snap = sim.snapshot(5).unwrap();
    assert!((snap.time().unwrap() - 10.0).abs() < 1e-12);
    let arr = snap.fluid_density("dust1").unwrap();
    assert_eq!(arr.dim(), (1, 2, 3));
    assert!((arr[[0, 1, 2]] - 5.25).abs() < 1e-6);

    fs::remove_dir_all(&dir).unwrap();
}
