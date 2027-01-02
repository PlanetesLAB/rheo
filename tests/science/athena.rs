use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use hdf5_metno as hdf5;
use hdf5_metno::types::{FixedAscii, VarLenUnicode};
use ndarray::{Array2, Array5};

use rheo::athena::Athdf;
use rheo::units::CoordinateSystem;

fn temp_path(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("rheo_athdf_{tag}_{nanos}.athdf"))
}

fn write_synthetic_smr_athdf(path: &Path) {
    let file = hdf5::File::create(path).unwrap();

    file.new_attr::<f64>()
        .create("Time")
        .unwrap()
        .write_scalar(&1.5)
        .unwrap();
    file.new_attr::<i32>()
        .create("NumCycles")
        .unwrap()
        .write_scalar(&42)
        .unwrap();
    file.new_attr::<FixedAscii<16>>()
        .create("Coordinates")
        .unwrap()
        .write_scalar(&FixedAscii::<16>::from_ascii("cartesian").unwrap())
        .unwrap();
    file.new_attr::<i32>()
        .shape(3)
        .create("RootGridSize")
        .unwrap()
        .write(&[4i32, 4, 1])
        .unwrap();
    file.new_attr::<f64>()
        .shape(3)
        .create("RootGridX1")
        .unwrap()
        .write(&[0.0, 4.0, 1.0])
        .unwrap();
    file.new_attr::<f64>()
        .shape(3)
        .create("RootGridX2")
        .unwrap()
        .write(&[0.0, 4.0, 1.0])
        .unwrap();
    file.new_attr::<f64>()
        .shape(3)
        .create("RootGridX3")
        .unwrap()
        .write(&[0.0, 1.0, 1.0])
        .unwrap();
    file.new_attr::<i32>()
        .shape(3)
        .create("MeshBlockSize")
        .unwrap()
        .write(&[2i32, 2, 1])
        .unwrap();
    file.new_attr::<i32>()
        .create("NumMeshBlocks")
        .unwrap()
        .write_scalar(&7)
        .unwrap();
    file.new_attr::<i32>()
        .create("MaxLevel")
        .unwrap()
        .write_scalar(&1)
        .unwrap();

    let ds_names = [VarLenUnicode::from_str("prim").unwrap()];
    file.new_attr::<VarLenUnicode>()
        .shape(1)
        .create("DatasetNames")
        .unwrap()
        .write(&ds_names)
        .unwrap();
    file.new_attr::<i32>()
        .shape(1)
        .create("NumVariables")
        .unwrap()
        .write(&[1i32])
        .unwrap();
    let var_names = [FixedAscii::<8>::from_ascii("rho").unwrap()];
    file.new_attr::<FixedAscii<8>>()
        .shape(1)
        .create("VariableNames")
        .unwrap()
        .write(&var_names)
        .unwrap();

    let levels = [0i32, 0, 0, 1, 1, 1, 1];
    file.new_dataset_builder()
        .with_data(&levels)
        .create("Levels")
        .unwrap();

    let locs = Array2::from_shape_vec(
        (7, 3),
        vec![
            0i64, 0, 0, 1, 0, 0, 0, 1, 0, 2, 2, 0, 3, 2, 0, 2, 3, 0, 3, 3, 0,
        ],
    )
    .unwrap();
    file.new_dataset_builder()
        .with_data(&locs)
        .create("LogicalLocations")
        .unwrap();

    let mut x1f = Array2::<f64>::zeros((7, 3));
    let mut x2f = Array2::<f64>::zeros((7, 3));
    let mut x3f = Array2::<f64>::zeros((7, 2));
    let mut x1v = Array2::<f64>::zeros((7, 2));
    let mut x2v = Array2::<f64>::zeros((7, 2));
    let mut x3v = Array2::<f64>::zeros((7, 1));
    let mut prim = Array5::<f32>::zeros((1, 7, 1, 2, 2));

    let block_values = [1.0f32, 2.0, 3.0, 10.0, 20.0, 30.0, 40.0];
    for b in 0..7 {
        let dx = if levels[b] == 0 { 1.0 } else { 0.5 };
        let (x0, y0) = (
            locs[[b, 0]] as f64 * 2.0 * dx,
            locs[[b, 1]] as f64 * 2.0 * dx,
        );
        for i in 0..3 {
            let step = i as f64 * dx;
            x1f[[b, i]] = x0 + step;
            x2f[[b, i]] = y0 + step;
        }
        for i in 0..2 {
            let step = (i as f64 + 0.5) * dx;
            x1v[[b, i]] = x0 + step;
            x2v[[b, i]] = y0 + step;
        }
        x3f[[b, 0]] = 0.0;
        x3f[[b, 1]] = 1.0;
        x3v[[b, 0]] = 0.5;
        for j in 0..2 {
            for i in 0..2 {
                prim[[0, b, 0, j, i]] = block_values[b];
            }
        }
    }

    file.new_dataset_builder()
        .with_data(&x1f)
        .create("x1f")
        .unwrap();
    file.new_dataset_builder()
        .with_data(&x2f)
        .create("x2f")
        .unwrap();
    file.new_dataset_builder()
        .with_data(&x3f)
        .create("x3f")
        .unwrap();
    file.new_dataset_builder()
        .with_data(&x1v)
        .create("x1v")
        .unwrap();
    file.new_dataset_builder()
        .with_data(&x2v)
        .create("x2v")
        .unwrap();
    file.new_dataset_builder()
        .with_data(&x3v)
        .create("x3v")
        .unwrap();
    file.new_dataset_builder()
        .with_data(&prim)
        .create("prim")
        .unwrap();
}

#[test]
fn reads_smr_athdf_with_prolongation_and_conservative_restriction() {
    let path = temp_path("smr");
    write_synthetic_smr_athdf(&path);

    let ath = Athdf::open(&path).unwrap();
    assert!((ath.time() - 1.5).abs() < 1e-15);
    assert_eq!(ath.coordinates(), Some(CoordinateSystem::Cartesian));
    assert_eq!(ath.max_level(), 1);
    assert_eq!(ath.resolve_variable("dens"), Some("rho"));
    assert_eq!(ath.find_block([3.2, 3.2, 0.5], None), Some(6));

    // Uniform at max_level (1): 8x8x1 grid with coarse blocks prolongated.
    let refined = ath.read_uniform("rho", Some(1)).unwrap();
    assert_eq!(refined.data.dim(), (1, 8, 8));
    assert!((refined.data[[0, 0, 0]] - 1.0).abs() < 1e-6);
    assert!((refined.data[[0, 7, 7]] - 40.0).abs() < 1e-6);

    // Uniform at level 0: 4x4x1 grid with refined quadrant restricted conservatively.
    let coarse = ath.read_uniform("rho", Some(0)).unwrap();
    assert_eq!(coarse.data.dim(), (1, 4, 4));
    assert!((coarse.data[[0, 0, 0]] - 1.0).abs() < 1e-6);
    assert!((coarse.data[[0, 2, 2]] - 10.0).abs() < 1e-6);
    assert!((coarse.data[[0, 2, 3]] - 20.0).abs() < 1e-6);
    assert!((coarse.data[[0, 3, 2]] - 30.0).abs() < 1e-6);
    assert!((coarse.data[[0, 3, 3]] - 40.0).abs() < 1e-6);

    // Level-0 grid via level_grid fills the refined void identically.
    let lev0 = ath.level_grid("rho", 0).unwrap();
    assert_eq!(lev0.data.dim(), (1, 4, 4));
    assert!((lev0.data[[0, 3, 3]] - 40.0).abs() < 1e-6);

    // Level-1 grid covers only the 4x4 refined quadrant [2, 4] x [2, 4].
    let lev1 = ath.level_grid("rho", 1).unwrap();
    assert_eq!(lev1.data.dim(), (1, 4, 4));
    assert!((lev1.x1f[0] - 2.0).abs() < 1e-12);
    assert!((lev1.x1f[4] - 4.0).abs() < 1e-12);
    assert!((lev1.data[[0, 0, 0]] - 10.0).abs() < 1e-6);
    assert!((lev1.data[[0, 3, 3]] - 40.0).abs() < 1e-6);

    fs::remove_file(&path).unwrap();
}
