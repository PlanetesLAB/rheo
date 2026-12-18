//! Reader for `RAMSES` octree AMR simulation outputs (`output_XXXXX/`).
//!
//! # Mesh representation
//!
//! `RAMSES` stores an adaptive octree split across `ncpu` Fortran unformatted
//! files (`amr_XXXXX.outYYYYY` and `hydro_XXXXX.outYYYYY`). [`Snapshot::read_leaves`]
//! skips MPI ghost/boundary octs (`ibound != icpu`) and internal refined cells
//! (`son != 0`), returning only owned leaf cells in a Structure-of-Arrays
//! [`LeafCells`] container with exact cell centers, cell widths $\Delta x$,
//! refinement levels, and hydro/MHD variables in code units.
//!
//! Call [`Snapshot::unit_scale`] to obtain a CGS [`UnitScale`] built directly
//! from `unit_l`, `unit_d`, and `unit_t` in `info_XXXXX.txt`.

pub mod info;
pub mod sink;

mod fortran;

use std::collections::BTreeMap;
use std::fs;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use planetes_ext::types::{RMatrix, RVector};

use crate::error::Result;
use crate::error::RheoError;
use crate::units::CoordinateSystem;
use crate::units::UnitScale;

use fortran::FortranReader;
pub use info::Info;
use info::{default_hydro_variable_names, parse_hydro_descriptor};
pub use sink::Sink;

/// Owned leaf cells extracted from a `RAMSES` AMR/hydro snapshot.
///
/// Positions and cell widths are in code box units (`[0, boxlen]`). Multiply by
/// [`UnitScale::length_cm`], [`UnitScale::density_g_cm3`], [`UnitScale::velocity_cm_s`],
/// etc., from [`Snapshot::unit_scale`] to convert to CGS.
#[derive(Debug, Clone)]
pub struct LeafCells {
    /// Number of spatial dimensions (`1`, `2`, or `3`).
    pub ndim: usize,
    /// Cell-center coordinates of shape `(n_leaves, ndim)` in code units.
    pub positions: RMatrix,
    /// Cell widths $\Delta x$ of length `n_leaves` in code units.
    pub cell_sizes: RVector,
    /// AMR refinement level (1-based) of each leaf cell.
    pub levels: Vec<u8>,
    /// Hydro/MHD variable arrays by name, each of length `n_leaves`.
    pub fields: BTreeMap<String, RVector>,
}

impl LeafCells {
    /// Total number of leaf cells.
    #[must_use]
    pub fn len(&self) -> usize {
        self.levels.len()
    }

    /// Returns `true` if no leaf cells were read.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }

    /// Look up a hydro/MHD field by name (e.g., `"density"`, `"velocity_x"`, `"pressure"`).
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&RVector> {
        self.fields.get(name)
    }

    /// Compute cell-centered magnetic field components `[Bx, By, Bz]` by averaging
    /// face-centered left/right states (`0.5 * (B_*_left + B_*_right)`), if all
    /// six MHD face components are loaded.
    #[must_use]
    pub fn cell_centered_magnetic_field(&self) -> Option<[RVector; 3]> {
        let avg = |left: &str, right: &str| -> Option<RVector> {
            Some((self.fields.get(left)? + self.fields.get(right)?) * 0.5)
        };
        Some([
            avg("B_x_left", "B_x_right")?,
            avg("B_y_left", "B_y_right")?,
            avg("B_z_left", "B_z_right")?,
        ])
    }
}

/// Handle to a `RAMSES` snapshot directory (`output_XXXXX/`).
#[derive(Debug, Clone)]
pub struct Snapshot {
    dir: PathBuf,
    output_tag: String,
    info: Info,
    nvar: usize,
    gamma: f64,
    variable_names: Vec<String>,
    sinks: Vec<Sink>,
}

impl Snapshot {
    /// Open a `RAMSES` `output_XXXXX/` directory, parsing `info_XXXXX.txt`,
    /// `hydro_file_descriptor.txt` (if present), `sink_XXXXX.csv` (if present),
    /// and the hydro header from CPU 1.
    ///
    /// # Errors
    /// Returns an error if `info_XXXXX.txt` or `hydro_XXXXX.out00001` cannot be
    /// located or parsed.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let output_tag = detect_output_tag(&dir)?;
        let info = Info::from_file(dir.join(format!("info_{output_tag}.txt")))?;

        let hydro1_path = cpu_file_path(&dir, "hydro", &output_tag, 1)?;
        let (nvar, gamma) = read_hydro_header(&hydro1_path)?;

        let desc_path = dir.join("hydro_file_descriptor.txt");
        let variable_names = if desc_path.is_file() {
            let desc_text =
                fs::read_to_string(&desc_path).map_err(|err| RheoError::io(&desc_path, err))?;
            let parsed = parse_hydro_descriptor(&desc_text);
            if parsed.len() == nvar {
                parsed
            } else {
                default_hydro_variable_names(info.ndim, nvar)
            }
        } else {
            default_hydro_variable_names(info.ndim, nvar)
        };

        let sink_path = dir.join(format!("sink_{output_tag}.csv"));
        let sinks = if sink_path.is_file() {
            Sink::from_csv_file(&sink_path)?
        } else {
            Vec::new()
        };

        Ok(Self {
            dir,
            output_tag,
            info,
            nvar,
            gamma,
            variable_names,
            sinks,
        })
    }

    /// Snapshot directory path.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Five-digit snapshot tag (e.g., `"00010"`).
    #[must_use]
    pub fn output_tag(&self) -> &str {
        &self.output_tag
    }

    /// Parsed `info_XXXXX.txt` metadata.
    #[must_use]
    pub const fn info(&self) -> &Info {
        &self.info
    }

    /// Coordinate geometry (`RAMSES` octrees are Cartesian).
    #[must_use]
    pub const fn coordinates(&self) -> CoordinateSystem {
        CoordinateSystem::Cartesian
    }

    /// Adiabatic index $\gamma$ recorded in `hydro_XXXXX.out00001`.
    #[must_use]
    pub const fn gamma(&self) -> f64 {
        self.gamma
    }

    /// Number of hydro/MHD variables stored per cell.
    #[must_use]
    pub const fn nvar(&self) -> usize {
        self.nvar
    }

    /// Ordered hydro/MHD variable names.
    #[must_use]
    pub fn variable_names(&self) -> &[String] {
        &self.variable_names
    }

    /// Sink particles parsed from `sink_XXXXX.csv` (empty if none exist).
    #[must_use]
    pub fn sinks(&self) -> &[Sink] {
        &self.sinks
    }

    /// CGS [`UnitScale`] built from `unit_l`, `unit_d`, and `unit_t`.
    ///
    /// # Errors
    /// Propagates errors from [`Info::unit_scale`].
    pub fn unit_scale(&self) -> Result<UnitScale> {
        self.info.unit_scale()
    }

    /// Read owned leaf cells across all MPI domains (or a chosen subset of 1-based
    /// CPU IDs) for all or a subset of variables.
    ///
    /// Passing `cpus = None` reads `1..=info.ncpu`. Passing `variables = None` reads
    /// every hydro/MHD variable; passing a slice such as `Some(&["density", "pressure"])`
    /// skips unselected binary records without allocating them.
    ///
    /// # Errors
    /// Returns an error if any requested CPU ID is out of range (`1..=ncpu`), a
    /// requested variable name does not exist, or an AMR/hydro binary file is missing
    /// or corrupt.
    pub fn read_leaves(
        &self,
        cpus: Option<&[usize]>,
        variables: Option<&[&str]>,
    ) -> Result<LeafCells> {
        let cpu_list: Vec<usize> = match cpus {
            Some(list) => {
                for &cpu in list {
                    if cpu == 0 || cpu > self.info.ncpu {
                        return Err(RheoError::parse(
                            &self.dir,
                            format!("CPU id {cpu} out of valid range 1..={}", self.info.ncpu),
                        ));
                    }
                }
                list.to_vec()
            }
            None => (1..=self.info.ncpu).collect(),
        };

        let selected_vars = self.resolve_selected_vars(variables)?;
        let mut positions_flat: Vec<f64> = Vec::new();
        let mut cell_sizes: Vec<f64> = Vec::new();
        let mut levels: Vec<u8> = Vec::new();
        let mut field_vecs: Vec<Vec<f64>> = vec![Vec::new(); selected_vars.len()];

        for cpu in cpu_list {
            let amr_path = cpu_file_path(&self.dir, "amr", &self.output_tag, cpu)?;
            let hydro_path = cpu_file_path(&self.dir, "hydro", &self.output_tag, cpu)?;
            read_cpu_leaves(
                cpu,
                &amr_path,
                &hydro_path,
                &self.info,
                &selected_vars,
                &mut positions_flat,
                &mut cell_sizes,
                &mut levels,
                &mut field_vecs,
            )?;
        }

        let n_leaves = levels.len();
        let positions = RMatrix::from_shape_vec((n_leaves, self.info.ndim), positions_flat)?;
        let mut fields = BTreeMap::new();
        for ((_, name), vec) in selected_vars.into_iter().zip(field_vecs) {
            fields.insert(name, RVector::from_vec(vec));
        }

        Ok(LeafCells {
            ndim: self.info.ndim,
            positions,
            cell_sizes: RVector::from_vec(cell_sizes),
            levels,
            fields,
        })
    }

    fn resolve_selected_vars(&self, variables: Option<&[&str]>) -> Result<Vec<(usize, String)>> {
        match variables {
            None => Ok(self
                .variable_names
                .iter()
                .enumerate()
                .map(|(i, n)| (i, n.clone()))
                .collect()),
            Some(names) => names
                .iter()
                .map(|&name| {
                    let idx = self
                        .variable_names
                        .iter()
                        .position(|v| v == name)
                        .ok_or_else(|| {
                            RheoError::parse(
                                &self.dir,
                                format!(
                                    "RAMSES variable '{name}' not found; available: {:?}",
                                    self.variable_names
                                ),
                            )
                        })?;
                    Ok((idx, name.to_string()))
                })
                .collect(),
        }
    }
}

fn detect_output_tag(dir: &Path) -> Result<String> {
    if let Some(name) = dir.file_name().and_then(|n| n.to_str())
        && let Some(tag) = name.strip_prefix("output_")
        && dir.join(format!("info_{tag}.txt")).is_file()
    {
        return Ok(tag.to_string());
    }

    let entries = fs::read_dir(dir).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            RheoError::MissingFile(dir.to_path_buf())
        } else {
            RheoError::io(dir, err)
        }
    })?;
    for entry in entries {
        let entry = entry.map_err(|err| RheoError::io(dir, err))?;
        let fname = entry.file_name();
        if let Some(s) = fname.to_str()
            && let Some(rest) = s.strip_prefix("info_")
            && let Some(tag) = rest.strip_suffix(".txt")
        {
            return Ok(tag.to_string());
        }
    }

    Err(RheoError::MissingFile(dir.join("info_XXXXX.txt")))
}

fn cpu_file_path(dir: &Path, kind: &str, tag: &str, cpu: usize) -> Result<PathBuf> {
    let filename = format!("{kind}_{tag}.out{cpu:05}");
    let direct = dir.join(&filename);
    if direct.is_file() {
        return Ok(direct);
    }

    // Check IOGROUPSIZEREP subdirectories (`group_00001/`, ...).
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if name.to_str().is_some_and(|s| s.starts_with("group_")) {
                let candidate = entry.path().join(&filename);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }

    Err(RheoError::MissingFile(direct))
}

fn read_hydro_header(path: &Path) -> Result<(usize, f64)> {
    let file = File::open(path).map_err(|err| RheoError::io(path, err))?;
    let mut reader = FortranReader::new(BufReader::new(file), path)?;
    let _ncpu = reader.read_i32()?;
    let nvar = usize::try_from(reader.read_i32()?)
        .map_err(|_| RheoError::parse(path, "negative nvar in RAMSES hydro header"))?;
    let _ndim = reader.read_i32()?;
    let _nlevelmax = reader.read_i32()?;
    let _nboundary = reader.read_i32()?;
    let gamma = reader.read_f64()?;
    Ok((nvar, gamma))
}

struct AmrHeader {
    ncpu: usize,
    ndim: usize,
    nlevelmax: usize,
    nboundary: usize,
    numbl: Vec<usize>,
    numbb: Vec<usize>,
}

fn read_amr_header(reader: &mut FortranReader<BufReader<File>>, path: &Path) -> Result<AmrHeader> {
    let ncpu = usize::try_from(reader.read_i32()?)
        .map_err(|_| RheoError::parse(path, "negative ncpu in AMR header"))?;
    let ndim = usize::try_from(reader.read_i32()?)
        .map_err(|_| RheoError::parse(path, "negative ndim in AMR header"))?;
    let _nx_ny_nz = reader.read_i32_vec()?;
    let nlevelmax = usize::try_from(reader.read_i32()?)
        .map_err(|_| RheoError::parse(path, "negative nlevelmax in AMR header"))?;
    let _ngridmax = reader.read_i32()?;
    let nboundary = usize::try_from(reader.read_i32()?)
        .map_err(|_| RheoError::parse(path, "negative nboundary in AMR header"))?;
    let _ngrid_current = reader.read_i32()?;
    let _boxlen = reader.read_f64()?;

    // Time and cosmology records (12 records total: noutput..mass_sph).
    for _ in 0..12 {
        reader.skip_record()?;
    }

    // Level linked lists: headl, taill, numbl, numbtot.
    reader.skip_record()?;
    reader.skip_record()?;
    let numbl: Vec<usize> = reader
        .read_i32_vec()?
        .into_iter()
        .map(|n| usize::try_from(n).map_err(|_| RheoError::parse(path, "negative numbl entry")))
        .collect::<Result<_>>()?;
    reader.skip_record()?;

    // Simple boundary linked lists (only written when nboundary > 0).
    let bound_counts = if nboundary > 0 {
        reader.skip_record()?;
        reader.skip_record()?;
        reader
            .read_i32_vec()?
            .into_iter()
            .map(|n| usize::try_from(n).map_err(|_| RheoError::parse(path, "negative numbb entry")))
            .collect::<Result<_>>()?
    } else {
        Vec::new()
    };

    // Free memory record.
    reader.skip_record()?;

    // Ordering string and domain boundary records.
    let ordering = reader.read_string()?;
    if ordering == "bisection" {
        for _ in 0..5 {
            reader.skip_record()?;
        }
    } else {
        reader.skip_record()?;
    }

    // Coarse level: son, flag1, cpu_map.
    for _ in 0..3 {
        reader.skip_record()?;
    }

    Ok(AmrHeader {
        ncpu,
        ndim,
        nlevelmax,
        nboundary,
        numbl,
        numbb: bound_counts,
    })
}

#[allow(clippy::too_many_arguments)]
fn read_cpu_leaves(
    cpu: usize,
    amr_path: &Path,
    hydro_path: &Path,
    info: &Info,
    selected_vars: &[(usize, String)],
    positions_flat: &mut Vec<f64>,
    cell_sizes: &mut Vec<f64>,
    levels: &mut Vec<u8>,
    field_vecs: &mut [Vec<f64>],
) -> Result<()> {
    let amr_file = File::open(amr_path).map_err(|err| RheoError::io(amr_path, err))?;
    let mut amr = FortranReader::new(BufReader::new(amr_file), amr_path)?;
    let hdr = read_amr_header(&mut amr, amr_path)?;

    let hydro_file = File::open(hydro_path).map_err(|err| RheoError::io(hydro_path, err))?;
    let mut hydro = FortranReader::new(BufReader::new(hydro_file), hydro_path)?;
    let _h_ncpu = hydro.read_i32()?;
    let nvar = usize::try_from(hydro.read_i32()?)
        .map_err(|_| RheoError::parse(hydro_path, "negative nvar in hydro file"))?;
    let _h_ndim = hydro.read_i32()?;
    let _h_nlevelmax = hydro.read_i32()?;
    let _h_nboundary = hydro.read_i32()?;
    let _h_gamma = hydro.read_f64()?;

    let ndim = hdr.ndim;
    let twotondim = 1usize << ndim;
    let twondim = 2 * ndim;

    // Map hydro variable index -> slot in selected_vars (if requested).
    let mut var_slot = vec![None; nvar];
    for (slot, &(ivar, _)) in selected_vars.iter().enumerate() {
        var_slot[ivar] = Some(slot);
    }

    for ilevel in 1..=hdr.nlevelmax {
        let dx_unit = 0.5_f64.powi(i32::try_from(ilevel).expect("ilevel fits i32"));
        let dx_phys = dx_unit * info.boxlen;
        let level_u8 = u8::try_from(ilevel).unwrap_or(u8::MAX);

        for ibound in 1..=(hdr.ncpu + hdr.nboundary) {
            let ncache_amr = if ibound <= hdr.ncpu {
                hdr.numbl[(ibound - 1) + (ilevel - 1) * hdr.ncpu]
            } else {
                hdr.numbb[(ibound - hdr.ncpu - 1) + (ilevel - 1) * hdr.nboundary]
            };

            let _file_ilevel = hydro.read_i32()?;
            let ncache_hydro = usize::try_from(hydro.read_i32()?)
                .map_err(|_| RheoError::parse(hydro_path, "negative ncache in hydro file"))?;
            if ncache_hydro != ncache_amr {
                return Err(RheoError::InvalidDimensions {
                    context: format!(
                        "ncache mismatch between AMR and hydro at level {ilevel}, ibound {ibound}"
                    ),
                    expected: ncache_amr,
                    actual: ncache_hydro,
                });
            }

            if ncache_amr == 0 {
                continue;
            }

            if ibound != cpu {
                // Skip AMR records: ind_grid, next, prev (3) + xg (ndim) + father (1)
                // + nbor (2*ndim) + son (2^ndim) + cpu_map (2^ndim) + flag1 (2^ndim).
                let amr_skip = 4 + ndim + twondim + 3 * twotondim;
                for _ in 0..amr_skip {
                    amr.skip_record()?;
                }
                for _ in 0..(twotondim * nvar) {
                    hydro.skip_record()?;
                }
                continue;
            }

            read_owned_octs(
                &mut amr,
                &mut hydro,
                ncache_amr,
                ndim,
                dx_unit,
                dx_phys,
                info.boxlen,
                level_u8,
                &var_slot,
                positions_flat,
                cell_sizes,
                levels,
                field_vecs,
            )?;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn read_owned_octs(
    amr: &mut FortranReader<BufReader<File>>,
    hydro: &mut FortranReader<BufReader<File>>,
    ncache: usize,
    ndim: usize,
    dx_unit: f64,
    dx_phys: f64,
    boxlen: f64,
    level_u8: u8,
    var_slot: &[Option<usize>],
    positions_flat: &mut Vec<f64>,
    cell_sizes: &mut Vec<f64>,
    levels: &mut Vec<u8>,
    field_vecs: &mut [Vec<f64>],
) -> Result<()> {
    let twotondim = 1usize << ndim;
    let twondim = 2 * ndim;

    // Owned octs: skip ind_grid, next, prev.
    for _ in 0..3 {
        amr.skip_record()?;
    }
    let mut xg = Vec::with_capacity(ndim);
    for _ in 0..ndim {
        xg.push(amr.read_real_vec(ncache)?);
    }
    // Skip father + 2*ndim nbor records.
    for _ in 0..=twondim {
        amr.skip_record()?;
    }
    let mut sons = Vec::with_capacity(twotondim);
    for _ in 0..twotondim {
        sons.push(amr.read_i32_vec()?);
    }
    // Skip cpu_map + flag1 records.
    for _ in 0..(2 * twotondim) {
        amr.skip_record()?;
    }

    // Read hydro cell values per octant and keep only leaf cells (son == 0).
    for (ind, son_octant) in sons.iter().enumerate() {
        let mut leaf_indices = Vec::new();
        for (ig, &son_val) in son_octant.iter().enumerate() {
            if son_val == 0 {
                leaf_indices.push(ig);
            }
        }

        if leaf_indices.is_empty() {
            for _ in 0..var_slot.len() {
                hydro.skip_record()?;
            }
            continue;
        }

        for &ig in &leaf_indices {
            for (d, xg_d) in xg.iter().enumerate() {
                let bit = (ind >> d) & 1;
                let offset = if bit == 0 { -0.5 } else { 0.5 } * dx_unit;
                positions_flat.push((xg_d[ig] + offset) * boxlen);
            }
            cell_sizes.push(dx_phys);
            levels.push(level_u8);
        }

        for slot_opt in var_slot {
            if let Some(slot) = *slot_opt {
                let vals = hydro.read_real_vec(ncache)?;
                let dst = &mut field_vecs[slot];
                dst.reserve(leaf_indices.len());
                for &ig in &leaf_indices {
                    dst.push(vals[ig]);
                }
            } else {
                hydro.skip_record()?;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::fs::File;
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::time::SystemTime;
    use std::time::UNIX_EPOCH;

    use super::Snapshot;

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

    #[allow(clippy::too_many_lines)]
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
                    #[allow(clippy::cast_precision_loss)]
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
}
