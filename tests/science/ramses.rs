use std::fs;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use rheo::ramses::Snapshot;

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("rheo_ramses_{tag}_{nanos}/output_00001"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_rec(f: &mut File, payload: &[u8]) {
    let len = u32::try_from(payload.len()).unwrap();
    f.write_all(&len.to_le_bytes()).unwrap();
    f.write_all(payload).unwrap();
    f.write_all(&len.to_le_bytes()).unwrap();
}

fn write_i32_rec(f: &mut File, vals: &[i32]) {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    write_rec(f, &bytes);
}

fn write_f64_rec(f: &mut File, vals: &[f64]) {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    write_rec(f, &bytes);
}

fn write_synthetic_cpu(
    dir: &Path,
    cpu: usize,
    ncpu: usize,
    numbl: &[i32], // [ncpu * nlevelmax] column-major
    xg_l1: [f64; 3],
    sons_l1: [i32; 8],
    dens_l1: f64,
) {
    let ndim = 3usize;
    let nlevelmax = 2usize;
    let nvar = 11usize; // density, v(3), B_left(3), B_right(3), pressure

    let mut amr = File::create(dir.join(format!("amr_00001.out{cpu:05}"))).unwrap();
    write_i32_rec(&mut amr, &[i32::try_from(ncpu).unwrap()]);
    write_i32_rec(&mut amr, &[3]);
    write_i32_rec(&mut amr, &[1, 1, 1]);
    write_i32_rec(&mut amr, &[i32::try_from(nlevelmax).unwrap()]);
    write_i32_rec(&mut amr, &[100]);
    write_i32_rec(&mut amr, &[0]); // nboundary = 0
    write_i32_rec(&mut amr, &[1]);
    write_f64_rec(&mut amr, &[2.0]); // boxlen = 2.0
    for _ in 0..12 {
        write_i32_rec(&mut amr, &[0]);
    }
    write_i32_rec(&mut amr, &[0; 4]); // headl
    write_i32_rec(&mut amr, &[0; 4]); // taill
    write_i32_rec(&mut amr, numbl);
    write_i32_rec(&mut amr, &[0; 20]); // numbtot
    write_i32_rec(&mut amr, &[0; 5]); // free mem
    write_rec(&mut amr, b"hilbert ");
    write_f64_rec(&mut amr, &[0.0, 0.5, 1.0]); // bound_key
    for _ in 0..3 {
        write_i32_rec(&mut amr, &[1]); // coarse level
    }

    let mut hydro = File::create(dir.join(format!("hydro_00001.out{cpu:05}"))).unwrap();
    write_i32_rec(&mut hydro, &[i32::try_from(ncpu).unwrap()]);
    write_i32_rec(&mut hydro, &[i32::try_from(nvar).unwrap()]);
    write_i32_rec(&mut hydro, &[3]);
    write_i32_rec(&mut hydro, &[i32::try_from(nlevelmax).unwrap()]);
    write_i32_rec(&mut hydro, &[0]);
    write_f64_rec(&mut hydro, &[5.0 / 3.0]);

    for ilevel in 1..=nlevelmax {
        for ibound in 1..=ncpu {
            let ncache = numbl[(ibound - 1) + (ilevel - 1) * ncpu];
            write_i32_rec(&mut hydro, &[i32::try_from(ilevel).unwrap()]);
            write_i32_rec(&mut hydro, &[ncache]);
            if ncache == 0 {
                continue;
            }
            let nc = usize::try_from(ncache).unwrap();
            for _ in 0..3 {
                write_i32_rec(&mut amr, &vec![1; nc]);
            }
            for &coord in xg_l1.iter().take(ndim) {
                write_f64_rec(&mut amr, &vec![coord; nc]);
            }
            for _ in 0..=(2 * ndim) {
                write_i32_rec(&mut amr, &vec![0; nc]);
            }
            for &son in &sons_l1 {
                write_i32_rec(&mut amr, &vec![son; nc]);
            }
            for _ in 0..16 {
                write_i32_rec(&mut amr, &vec![1; nc]);
            }

            for ind in 0..8usize {
                let ind_f = ind as f64;
                let vals = [
                    dens_l1 + ind_f, // density
                    1.0,
                    2.0,
                    3.0, // velocities
                    2.0,
                    4.0,
                    6.0, // B_left
                    4.0,
                    6.0,
                    8.0,  // B_right
                    10.0, // pressure
                ];
                for v in vals {
                    write_f64_rec(&mut hydro, &vec![v; nc]);
                }
            }
        }
    }
}

#[test]
fn reads_multi_cpu_amr_leaves_and_mhd_fields() {
    let dir = temp_dir("mhd");

    fs::write(
        dir.join("info_00001.txt"),
        "\
ncpu        =          2
ndim        =          3
levelmin    =          1
levelmax    =          2
ngridmax    =        100
nstep_coarse=          5

boxlen      =  2.000000000000000E+00
time        =  1.000000000000000E+00
aexp        =  1.000000000000000E+00
H0          =  1.000000000000000E+00
omega_m     =  1.000000000000000E+00
omega_l     =  0.000000000000000E+00
omega_k     =  0.000000000000000E+00
omega_b     =  0.000000000000000E+00
unit_l      =  1.000000000000000E+18
unit_d      =  1.000000000000000E-20
unit_t      =  1.000000000000000E+12

ordering type=hilbert
",
    )
    .unwrap();

    fs::write(
        dir.join("hydro_file_descriptor.txt"),
        "\
# version: 1
# ivar, variable_name, variable_type
1, density, d
2, velocity_x, d
3, velocity_y, d
4, velocity_z, d
5, B_x_left, d
6, B_y_left, d
7, B_z_left, d
8, B_x_right, d
9, B_y_right, d
10, B_z_right, d
11, pressure, d
",
    )
    .unwrap();

    // CPU 1 owns 1 oct at level 1 (with octant 0 refined -> 7 leaves) and sees CPU 2's oct as ghost.
    // CPU 2 owns 1 oct at level 1 (all 8 octants leaves) and sees CPU 1's oct as ghost.
    let numbl = [1i32, 1, 0, 0];
    write_synthetic_cpu(
        &dir,
        1,
        2,
        &numbl,
        [0.5, 0.5, 0.5],
        [99, 0, 0, 0, 0, 0, 0, 0],
        10.0,
    );
    write_synthetic_cpu(
        &dir,
        2,
        2,
        &numbl,
        [0.5, 0.5, 0.5],
        [0, 0, 0, 0, 0, 0, 0, 0],
        100.0,
    );

    let snap = Snapshot::open(&dir).unwrap();
    assert_eq!(snap.output_tag(), "00001");
    assert!((snap.gamma() - 5.0 / 3.0).abs() < 1e-12);
    assert_eq!(snap.nvar(), 11);

    let leaves = snap.read_leaves(None, None).unwrap();
    // 7 leaves from CPU 1 + 8 leaves from CPU 2 = 15 owned leaves (ghosts skipped).
    assert_eq!(leaves.len(), 15);
    assert_eq!(leaves.positions.dim(), (15, 3));
    // Level 1 dx = 0.5 * boxlen (2.0) = 1.0.
    assert!((leaves.cell_sizes[0] - 1.0).abs() < 1e-15);
    // First leaf of CPU 1 is octant 1 (ix=1, iy=0, iz=0): xg=0.5, dx_unit=0.5 -> (0.75, 0.25, 0.25)*2.0 = (1.5, 0.5, 0.5).
    assert!((leaves.positions[[0, 0]] - 1.5).abs() < 1e-15);
    assert!((leaves.positions[[0, 1]] - 0.5).abs() < 1e-15);
    assert!((leaves.positions[[0, 2]] - 0.5).abs() < 1e-15);
    assert!((leaves.get("density").unwrap()[0] - 11.0).abs() < 1e-15);

    // Cell-centered B = 0.5 * ([2, 4, 6] + [4, 6, 8]) = [3, 5, 7].
    let [bx, by, bz] = leaves.cell_centered_magnetic_field().unwrap();
    assert!((bx[0] - 3.0).abs() < 1e-15);
    assert!((by[0] - 5.0).abs() < 1e-15);
    assert!((bz[0] - 7.0).abs() < 1e-15);

    // Selective variable read skips unneeded records cleanly.
    let dens_only = snap.read_leaves(Some(&[2]), Some(&["density"])).unwrap();
    assert_eq!(dens_only.len(), 8);
    assert_eq!(dens_only.fields.len(), 1);
    assert!((dens_only.get("density").unwrap()[0] - 100.0).abs() < 1e-15);

    fs::remove_dir_all(dir.parent().unwrap()).unwrap();
}
