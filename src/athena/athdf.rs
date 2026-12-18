//! Reader for `Athena++` `.athdf` HDF5 outputs with SMR/AMR MeshBlock support.
//!
//! # Array and coordinate conventions
//!
//! - Raw MeshBlock arrays returned by [`Athdf::read_blocks`] have shape
//!   `(num_blocks, nx3_mb, nx2_mb, nx1_mb)`.
//! - Assembled grids returned by [`Athdf::read_uniform`] and [`Athdf::level_grid`]
//!   have shape `(nx3, nx2, nx1)`, matching the crate-wide `(k, j, i)` layout.
//! - Coordinate axes follow `Athena++` conventions:
//!   - [`CoordinateSystem::Cartesian`]: $(x_1, x_2, x_3) = (x, y, z)$
//!   - [`CoordinateSystem::Cylindrical`]: $(x_1, x_2, x_3) = (R, \phi, z)$
//!   - [`CoordinateSystem::Spherical`]: $(x_1, x_2, x_3) = (r, \theta, \phi)$,
//!     where $\theta$ is colatitude.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use hdf5_metno as hdf5;
use hdf5_metno::types::TypeDescriptor;
use hdf5_metno::types::{FixedAscii, FixedUnicode, VarLenAscii, VarLenUnicode};
use ndarray::s;
use planetes_ext::types::{RMatrix, RTensor, RTensor4, RVector};

use crate::error::Result;
use crate::error::RheoError;
use crate::units::CoordinateSystem;

/// Uniformly resampled `Athena++` field assembled at a target refinement level.
#[derive(Debug, Clone)]
pub struct UniformGrid {
    /// Target refinement level (`0` is the root grid).
    pub level: i32,
    /// Recognized coordinate geometry, if standard Newtonian.
    pub coordinates: Option<CoordinateSystem>,
    /// Cell face coordinates along $x_1$ (length `nx1 + 1`).
    pub x1f: RVector,
    /// Cell face coordinates along $x_2$ (length `nx2 + 1`).
    pub x2f: RVector,
    /// Cell face coordinates along $x_3$ (length `nx3 + 1`).
    pub x3f: RVector,
    /// Volume-weighted cell center coordinates along $x_1$ (length `nx1`).
    pub x1v: RVector,
    /// Volume-weighted cell center coordinates along $x_2$ (length `nx2`).
    pub x2v: RVector,
    /// Volume-weighted cell center coordinates along $x_3$ (length `nx3`).
    pub x3v: RVector,
    /// Assembled field array of shape `(nx3, nx2, nx1)`.
    pub data: RTensor,
}

/// Contiguous single-level view of an `Athena++` AMR snapshot, with voids from
/// finer levels filled by conservative volume-weighted restriction.
///
/// Cells inside the level's bounding box that are not covered by any MeshBlock
/// at `level` or finer (possible on non-cuboidal AMR levels) are filled with `f64::NAN`.
#[derive(Debug, Clone)]
pub struct LevelGrid {
    /// Refinement level represented by this view.
    pub level: i32,
    /// Recognized coordinate geometry, if standard Newtonian.
    pub coordinates: Option<CoordinateSystem>,
    /// Cell face coordinates along $x_1$ over this level's bounding box.
    pub x1f: RVector,
    /// Cell face coordinates along $x_2$ over this level's bounding box.
    pub x2f: RVector,
    /// Cell face coordinates along $x_3$ over this level's bounding box.
    pub x3f: RVector,
    /// Volume-weighted cell centers along $x_1$ over this level's bounding box.
    pub x1v: RVector,
    /// Volume-weighted cell centers along $x_2$ over this level's bounding box.
    pub x2v: RVector,
    /// Volume-weighted cell centers along $x_3$ over this level's bounding box.
    pub x3v: RVector,
    /// Field array of shape `(nx3, nx2, nx1)` over this level's bounding box.
    pub data: RTensor,
}

/// Handle to an open `Athena++` `.athdf` HDF5 file.
///
/// Metadata and MeshBlock coordinates are loaded on [`Athdf::open`], while 3D
/// field datasets remain on disk and are read lazily on demand.
#[derive(Debug)]
pub struct Athdf {
    path: PathBuf,
    file: hdf5::File,
    time: f64,
    num_cycles: i64,
    coordinates_name: String,
    coordinates: Option<CoordinateSystem>,
    root_grid_size: [usize; 3],
    root_grid_x: [[f64; 3]; 3],
    block_size: [usize; 3],
    num_mesh_blocks: usize,
    max_level: i32,
    dataset_names: Vec<String>,
    num_variables: Vec<usize>,
    variable_names: Vec<String>,
    levels: Vec<i32>,
    logical_locations: Vec<[i64; 3]>,
    x1f: RMatrix,
    x2f: RMatrix,
    x3f: RMatrix,
    x1v: RMatrix,
    x2v: RMatrix,
    x3v: RMatrix,
}

impl Athdf {
    /// Open an `Athena++` `.athdf` file and load its MeshBlock metadata and coordinates.
    ///
    /// # Errors
    /// Returns [`RheoError::MissingFile`] if `path` does not exist,
    /// [`RheoError::Hdf5`] on HDF5 I/O or attribute errors, or
    /// [`RheoError::InvalidDimensions`] if dataset shapes are inconsistent.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if !path.is_file() {
            return Err(RheoError::MissingFile(path));
        }
        let file = hdf5::File::open(&path)?;

        let time = read_attr_f64(&file, "Time")?;
        let num_cycles = read_attr_i64_opt(&file, "NumCycles").unwrap_or(0);
        let coordinates_name = read_attr_string(&file, "Coordinates")?;
        let coordinates = parse_coordinates(&coordinates_name);

        let root_grid_size = read_attr_usize3(&file, "RootGridSize")?;
        let root_grid_x = [
            read_attr_f64_3(&file, "RootGridX1")?,
            read_attr_f64_3(&file, "RootGridX2")?,
            read_attr_f64_3(&file, "RootGridX3")?,
        ];
        let block_size = read_attr_usize3(&file, "MeshBlockSize")?;
        let num_mesh_blocks = usize::try_from(read_attr_i64(&file, "NumMeshBlocks")?)
            .map_err(|_| RheoError::parse(&path, "negative NumMeshBlocks"))?;
        let max_level = i32::try_from(read_attr_i64(&file, "MaxLevel")?)
            .map_err(|_| RheoError::parse(&path, "MaxLevel out of i32 range"))?;

        let dataset_names = read_attr_string_vec(&file, "DatasetNames")?;
        let num_variables: Vec<usize> = file
            .attr("NumVariables")?
            .read_raw::<i64>()?
            .into_iter()
            .map(|n| {
                usize::try_from(n).map_err(|_| RheoError::parse(&path, "negative NumVariables"))
            })
            .collect::<Result<_>>()?;
        let variable_names = read_attr_string_vec(&file, "VariableNames")?;

        let levels: Vec<i32> = file.dataset("Levels")?.read_raw::<i32>()?;
        let locs_2d = file.dataset("LogicalLocations")?.read_2d::<i64>()?;
        if locs_2d.nrows() != num_mesh_blocks || locs_2d.ncols() != 3 {
            return Err(RheoError::InvalidDimensions {
                context: "LogicalLocations".to_string(),
                expected: num_mesh_blocks * 3,
                actual: locs_2d.len(),
            });
        }
        let logical_locations: Vec<[i64; 3]> = (0..num_mesh_blocks)
            .map(|b| [locs_2d[[b, 0]], locs_2d[[b, 1]], locs_2d[[b, 2]]])
            .collect();

        let x1f = file.dataset("x1f")?.read_2d::<f64>()?;
        let x2f = file.dataset("x2f")?.read_2d::<f64>()?;
        let x3f = file.dataset("x3f")?.read_2d::<f64>()?;
        let x1v = file.dataset("x1v")?.read_2d::<f64>()?;
        let x2v = file.dataset("x2v")?.read_2d::<f64>()?;
        let x3v = file.dataset("x3v")?.read_2d::<f64>()?;

        Ok(Self {
            path,
            file,
            time,
            num_cycles,
            coordinates_name,
            coordinates,
            root_grid_size,
            root_grid_x,
            block_size,
            num_mesh_blocks,
            max_level,
            dataset_names,
            num_variables,
            variable_names,
            levels,
            logical_locations,
            x1f,
            x2f,
            x3f,
            x1v,
            x2v,
            x3v,
        })
    }

    /// Source `.athdf` file path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Simulation time in code units.
    #[must_use]
    pub const fn time(&self) -> f64 {
        self.time
    }

    /// Cycle index recorded in the HDF5 header.
    #[must_use]
    pub const fn num_cycles(&self) -> i64 {
        self.num_cycles
    }

    /// Raw coordinate system string from the `Coordinates` attribute.
    #[must_use]
    pub fn coordinates_name(&self) -> &str {
        &self.coordinates_name
    }

    /// Recognized Newtonian [`CoordinateSystem`], if applicable.
    #[must_use]
    pub const fn coordinates(&self) -> Option<CoordinateSystem> {
        self.coordinates
    }

    /// Root-level cell counts `[nx1, nx2, nx3]`.
    #[must_use]
    pub const fn root_grid_size(&self) -> [usize; 3] {
        self.root_grid_size
    }

    /// Root-grid extents `[min, max, ratio]` along each axis `[x1, x2, x3]`.
    #[must_use]
    pub const fn root_grid_x(&self) -> [[f64; 3]; 3] {
        self.root_grid_x
    }

    /// Per-MeshBlock cell counts `[nx1_mb, nx2_mb, nx3_mb]`.
    #[must_use]
    pub const fn block_size(&self) -> [usize; 3] {
        self.block_size
    }

    /// Number of MeshBlocks stored in the file.
    #[must_use]
    pub const fn num_mesh_blocks(&self) -> usize {
        self.num_mesh_blocks
    }

    /// Maximum refinement level present (`0` for a uniform mesh).
    #[must_use]
    pub const fn max_level(&self) -> i32 {
        self.max_level
    }

    /// HDF5 dataset names (e.g., `["prim"]`, `["cons", "B"]`).
    #[must_use]
    pub fn dataset_names(&self) -> &[String] {
        &self.dataset_names
    }

    /// All variable names stored across datasets (e.g., `["rho", "press", "vel1", ...]`).
    #[must_use]
    pub fn variable_names(&self) -> &[String] {
        &self.variable_names
    }

    /// Refinement level of each MeshBlock.
    #[must_use]
    pub fn levels(&self) -> &[i32] {
        &self.levels
    }

    /// Logical integer coordinates `[lx1, lx2, lx3]` of each MeshBlock at its level.
    #[must_use]
    pub fn logical_locations(&self) -> &[[i64; 3]] {
        &self.logical_locations
    }

    /// Face coordinates `x1f` of shape `(num_blocks, nx1_mb + 1)`.
    #[must_use]
    pub const fn x1f(&self) -> &RMatrix {
        &self.x1f
    }

    /// Face coordinates `x2f` of shape `(num_blocks, nx2_mb + 1)`.
    #[must_use]
    pub const fn x2f(&self) -> &RMatrix {
        &self.x2f
    }

    /// Face coordinates `x3f` of shape `(num_blocks, nx3_mb + 1)`.
    #[must_use]
    pub const fn x3f(&self) -> &RMatrix {
        &self.x3f
    }

    /// Cell-center coordinates `x1v` of shape `(num_blocks, nx1_mb)`.
    #[must_use]
    pub const fn x1v(&self) -> &RMatrix {
        &self.x1v
    }

    /// Cell-center coordinates `x2v` of shape `(num_blocks, nx2_mb)`.
    #[must_use]
    pub const fn x2v(&self) -> &RMatrix {
        &self.x2v
    }

    /// Cell-center coordinates `x3v` of shape `(num_blocks, nx3_mb)`.
    #[must_use]
    pub const fn x3v(&self) -> &RMatrix {
        &self.x3v
    }

    /// Resolve an exact variable name or coordinate-aware alias (e.g., `"rho"`/`"dens"`,
    /// `"vx"`/`"vr"` -> `"vel1"`, `"vphi"` -> `"vel2"` in cylindrical or `"vel3"` in spherical).
    #[must_use]
    pub fn resolve_variable(&self, name: &str) -> Option<&str> {
        if let Some(exact) = self.variable_names.iter().find(|v| v.as_str() == name) {
            return Some(exact.as_str());
        }
        let candidates: &[&str] = match name {
            "rho" | "dens" | "rhog" => &["rho", "dens"],
            "press" | "pres" | "P" => &["press"],
            "E" | "Etot" => &["Etot"],
            "vx" | "ux" if self.coordinates == Some(CoordinateSystem::Cartesian) => {
                &["vel1", "mom1"]
            }
            "vy" | "uy" if self.coordinates == Some(CoordinateSystem::Cartesian) => {
                &["vel2", "mom2"]
            }
            "vz" | "uz"
                if matches!(
                    self.coordinates,
                    Some(CoordinateSystem::Cartesian | CoordinateSystem::Cylindrical)
                ) =>
            {
                &["vel3", "mom3"]
            }
            "vr" | "ur"
                if matches!(
                    self.coordinates,
                    Some(CoordinateSystem::Cylindrical | CoordinateSystem::Spherical)
                ) =>
            {
                &["vel1", "mom1"]
            }
            "vphi" | "uphi" if self.coordinates == Some(CoordinateSystem::Cylindrical) => {
                &["vel2", "mom2"]
            }
            "vtheta" | "utheta" if self.coordinates == Some(CoordinateSystem::Spherical) => {
                &["vel2", "mom2"]
            }
            "vphi" | "uphi" if self.coordinates == Some(CoordinateSystem::Spherical) => {
                &["vel3", "mom3"]
            }
            _ => &[],
        };
        candidates.iter().find_map(|cand| {
            self.variable_names
                .iter()
                .find(|v| v.as_str() == *cand)
                .map(String::as_str)
        })
    }

    /// Find the MeshBlock index containing `pos = [x1, x2, x3]`.
    ///
    /// When `level` is `None`, returns the finest matching MeshBlock. When `level` is
    /// `Some(lev)`, returns a matching block at `lev` if one exists, or the finest
    /// matching block otherwise.
    #[must_use]
    pub fn find_block(&self, pos: [f64; 3], level: Option<i32>) -> Option<usize> {
        let mut best: Option<(i32, usize)> = None;
        for b in 0..self.num_mesh_blocks {
            let x1_ok = self.block_size[0] == 1
                || (pos[0] >= self.x1f[[b, 0]] && pos[0] <= self.x1f[[b, self.block_size[0]]]);
            let x2_ok = self.block_size[1] == 1
                || (pos[1] >= self.x2f[[b, 0]] && pos[1] <= self.x2f[[b, self.block_size[1]]]);
            let x3_ok = self.block_size[2] == 1
                || (pos[2] >= self.x3f[[b, 0]] && pos[2] <= self.x3f[[b, self.block_size[2]]]);
            if !(x1_ok && x2_ok && x3_ok) {
                continue;
            }
            let lev = self.levels[b];
            if level == Some(lev) {
                return Some(b);
            }
            if best.is_none_or(|(best_lev, _)| lev > best_lev) {
                best = Some((lev, b));
            }
        }
        best.map(|(_, idx)| idx)
    }

    /// Lazily read raw MeshBlock data for `var` as an [`RTensor4`] of shape
    /// `(num_blocks, nx3_mb, nx2_mb, nx1_mb)`.
    ///
    /// # Errors
    /// Returns [`RheoError::Parse`] if `var` is not present in the file, or
    /// [`RheoError::Hdf5`] on HDF5 read errors.
    pub fn read_blocks(&self, var: &str) -> Result<RTensor4> {
        let resolved = self.resolve_variable(var).ok_or_else(|| {
            RheoError::parse(
                &self.path,
                format!(
                    "variable '{var}' not found; available variables: {:?}",
                    self.variable_names
                ),
            )
        })?;
        let (dataset_name, local_idx) = self.locate_variable(resolved)?;
        let ds = self.file.dataset(dataset_name)?;
        let arr: RTensor4 = ds.read_slice(s![local_idx, .., .., .., ..])?;
        Ok(arr)
    }

    /// Assemble `var` onto a uniform 3D grid at `level` (defaulting to [`Self::max_level`]).
    ///
    /// Coarser MeshBlocks are prolongated by nearest-neighbor repetition, while finer
    /// MeshBlocks are restricted via exact coordinate volume-weighted averaging.
    ///
    /// # Errors
    /// Returns an error if `var` is unknown, `level` is negative, user-defined mesh
    /// spacing (`ratio == -1`) is used with mixed levels, or HDF5 reading fails.
    pub fn read_uniform(&self, var: &str, level: Option<i32>) -> Result<UniformGrid> {
        let target_level = level.unwrap_or(self.max_level);
        let nx = self.level_grid_dims(target_level)?;
        let blocks = self.read_blocks(var)?;

        let (x1f, x1v) = self.build_axis_coords(0, nx[0], target_level)?;
        let (x2f, x2v) = self.build_axis_coords(1, nx[1], target_level)?;
        let (x3f, x3v) = self.build_axis_coords(2, nx[2], target_level)?;

        let mut data = RTensor::zeros((nx[2], nx[1], nx[0]));
        let mut vol_weights = RTensor::zeros((nx[2], nx[1], nx[0]));
        let mut has_restricted = false;

        for b in 0..self.num_mesh_blocks {
            let block_level = self.levels[b];
            let block_slice = blocks.slice(s![b, .., .., ..]);
            if block_level <= target_level {
                self.prolongate_block(b, target_level, nx, [0, 0, 0], &block_slice, &mut data)?;
            } else {
                has_restricted = true;
                self.restrict_block(
                    b,
                    target_level,
                    nx,
                    [0, 0, 0],
                    &block_slice,
                    &mut data,
                    &mut vol_weights,
                )?;
            }
        }

        if has_restricted {
            for (val, &w) in data.iter_mut().zip(vol_weights.iter()) {
                if w > 0.0 {
                    *val /= w;
                }
            }
        }

        Ok(UniformGrid {
            level: target_level,
            coordinates: self.coordinates,
            x1f,
            x2f,
            x3f,
            x1v,
            x2v,
            x3v,
            data,
        })
    }

    /// Construct a contiguous view of refinement level `level`, conservatively
    /// restricting all finer MeshBlocks downward to fill void regions.
    ///
    /// Cells inside the bounding box of `level` (and finer blocks projected onto
    /// `level`) that have no covering MeshBlock are set to `f64::NAN`.
    ///
    /// # Errors
    /// Returns an error if `level` is outside `0..=max_level`, no MeshBlocks exist
    /// at or above `level`, or HDF5 reading fails.
    pub fn level_grid(&self, var: &str, level: i32) -> Result<LevelGrid> {
        if level < 0 || level > self.max_level {
            return Err(RheoError::parse(
                &self.path,
                format!(
                    "level {level} is outside valid range 0..={}",
                    self.max_level
                ),
            ));
        }

        let full_nx = self.level_grid_dims(level)?;
        let (min_idx, max_idx) = self.level_cell_bounds(level, full_nx)?;
        let blocks = self.read_blocks(var)?;

        let (faces_x1, centers_x1) = self.build_axis_coords(0, full_nx[0], level)?;
        let (faces_x2, centers_x2) = self.build_axis_coords(1, full_nx[1], level)?;
        let (faces_x3, centers_x3) = self.build_axis_coords(2, full_nx[2], level)?;

        let span = [
            max_idx[0] - min_idx[0],
            max_idx[1] - min_idx[1],
            max_idx[2] - min_idx[2],
        ];
        let mut data = RTensor::from_elem((span[2], span[1], span[0]), f64::NAN);
        let mut accum = RTensor::zeros((span[2], span[1], span[0]));
        let mut weights = RTensor::zeros((span[2], span[1], span[0]));

        for b in 0..self.num_mesh_blocks {
            let block_level = self.levels[b];
            if block_level < level {
                continue;
            }
            let block_slice = blocks.slice(s![b, .., .., ..]);
            if block_level == level {
                self.prolongate_block(b, level, full_nx, min_idx, &block_slice, &mut data)?;
            } else {
                self.restrict_block(
                    b,
                    level,
                    full_nx,
                    min_idx,
                    &block_slice,
                    &mut accum,
                    &mut weights,
                )?;
            }
        }

        for ((out, &acc), &w) in data.iter_mut().zip(accum.iter()).zip(weights.iter()) {
            if w > 0.0 {
                *out = acc / w;
            }
        }

        Ok(LevelGrid {
            level,
            coordinates: self.coordinates,
            x1f: faces_x1.slice(s![min_idx[0]..=max_idx[0]]).to_owned(),
            x2f: faces_x2.slice(s![min_idx[1]..=max_idx[1]]).to_owned(),
            x3f: faces_x3.slice(s![min_idx[2]..=max_idx[2]]).to_owned(),
            x1v: centers_x1.slice(s![min_idx[0]..max_idx[0]]).to_owned(),
            x2v: centers_x2.slice(s![min_idx[1]..max_idx[1]]).to_owned(),
            x3v: centers_x3.slice(s![min_idx[2]..max_idx[2]]).to_owned(),
            data,
        })
    }

    fn level_grid_dims(&self, level: i32) -> Result<[usize; 3]> {
        let shift = u32::try_from(level).map_err(|_| {
            RheoError::parse(
                &self.path,
                format!("refinement level must be nonnegative, got {level}"),
            )
        })?;
        let scale = 1usize << shift;
        Ok([
            if self.block_size[0] == 1 {
                1
            } else {
                self.root_grid_size[0] * scale
            },
            if self.block_size[1] == 1 {
                1
            } else {
                self.root_grid_size[1] * scale
            },
            if self.block_size[2] == 1 {
                1
            } else {
                self.root_grid_size[2] * scale
            },
        ])
    }

    fn level_cell_bounds(
        &self,
        level: i32,
        full_nx: [usize; 3],
    ) -> Result<([usize; 3], [usize; 3])> {
        let mut min_idx = [usize::MAX; 3];
        let mut max_idx = [0usize; 3];
        let mut found_any = false;

        for b in 0..self.num_mesh_blocks {
            if self.levels[b] < level {
                continue;
            }
            found_any = true;
            let shift = u32::try_from(self.levels[b] - level).unwrap_or(0);
            let s_fac = 1usize << shift;
            let loc = self.block_loc_usize(b)?;
            for d in 0..3 {
                if full_nx[d] == 1 {
                    min_idx[d] = 0;
                    max_idx[d] = 1;
                } else {
                    let lo = loc[d] * self.block_size[d] / s_fac;
                    let hi = (loc[d] + 1) * self.block_size[d] / s_fac;
                    min_idx[d] = min_idx[d].min(lo);
                    max_idx[d] = max_idx[d].max(hi);
                }
            }
        }

        if !found_any {
            return Err(RheoError::parse(
                &self.path,
                format!("no MeshBlocks exist at or above level {level}"),
            ));
        }
        Ok((min_idx, max_idx))
    }

    fn block_loc_usize(&self, b: usize) -> Result<[usize; 3]> {
        let loc = self.logical_locations[b];
        let l0 = usize::try_from(loc[0])
            .map_err(|_| RheoError::parse(&self.path, "negative LogicalLocations"))?;
        let l1 = usize::try_from(loc[1])
            .map_err(|_| RheoError::parse(&self.path, "negative LogicalLocations"))?;
        let l2 = usize::try_from(loc[2])
            .map_err(|_| RheoError::parse(&self.path, "negative LogicalLocations"))?;
        Ok([l0, l1, l2])
    }

    fn prolongate_block(
        &self,
        b: usize,
        target_level: i32,
        nx: [usize; 3],
        offset: [usize; 3],
        block_slice: &ndarray::ArrayView3<'_, f64>,
        dest: &mut RTensor,
    ) -> Result<()> {
        let shift = u32::try_from(target_level - self.levels[b]).unwrap_or(0);
        let s_fac = 1usize << shift;
        let loc = self.block_loc_usize(b)?;
        let i0 = if nx[0] > 1 {
            loc[0] * self.block_size[0] * s_fac - offset[0]
        } else {
            0
        };
        let j0 = if nx[1] > 1 {
            loc[1] * self.block_size[1] * s_fac - offset[1]
        } else {
            0
        };
        let k0 = if nx[2] > 1 {
            loc[2] * self.block_size[2] * s_fac - offset[2]
        } else {
            0
        };
        let si = if nx[0] > 1 { s_fac } else { 1 };
        let sj = if nx[1] > 1 { s_fac } else { 1 };
        let sk = if nx[2] > 1 { s_fac } else { 1 };

        for kb in 0..self.block_size[2] {
            for jb in 0..self.block_size[1] {
                for ib in 0..self.block_size[0] {
                    let val = block_slice[[kb, jb, ib]];
                    for dk in 0..sk {
                        for dj in 0..sj {
                            for di in 0..si {
                                dest[[k0 + kb * sk + dk, j0 + jb * sj + dj, i0 + ib * si + di]] =
                                    val;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn restrict_block(
        &self,
        b: usize,
        target_level: i32,
        nx: [usize; 3],
        offset: [usize; 3],
        block_slice: &ndarray::ArrayView3<'_, f64>,
        accum: &mut RTensor,
        weights: &mut RTensor,
    ) -> Result<()> {
        let shift = u32::try_from(self.levels[b] - target_level).unwrap_or(0);
        let s_fac = 1usize << shift;
        let si = if nx[0] > 1 { s_fac } else { 1 };
        let sj = if nx[1] > 1 { s_fac } else { 1 };
        let sk = if nx[2] > 1 { s_fac } else { 1 };
        let loc = self.block_loc_usize(b)?;
        let base_i = if nx[0] > 1 {
            loc[0] * self.block_size[0]
        } else {
            0
        };
        let base_j = if nx[1] > 1 {
            loc[1] * self.block_size[1]
        } else {
            0
        };
        let base_k = if nx[2] > 1 {
            loc[2] * self.block_size[2]
        } else {
            0
        };
        let active = [nx[0] > 1, nx[1] > 1, nx[2] > 1];

        for kb in 0..self.block_size[2] {
            let (x3m, x3p) = (self.x3f[[b, kb]], self.x3f[[b, kb + 1]]);
            let kd = (base_k + kb) / sk - offset[2];
            for jb in 0..self.block_size[1] {
                let (x2m, x2p) = (self.x2f[[b, jb]], self.x2f[[b, jb + 1]]);
                let jd = (base_j + jb) / sj - offset[1];
                for ib in 0..self.block_size[0] {
                    let (x1m, x1p) = (self.x1f[[b, ib]], self.x1f[[b, ib + 1]]);
                    let id = (base_i + ib) / si - offset[0];
                    let vol =
                        cell_volume(self.coordinates, (x1m, x1p), (x2m, x2p), (x3m, x3p), active);
                    accum[[kd, jd, id]] += vol * block_slice[[kb, jb, ib]];
                    weights[[kd, jd, id]] += vol;
                }
            }
        }
        Ok(())
    }

    /// Bounding boxes `[x1_min, x1_max, x2_min, x2_max, x3_min, x3_max]` for each
    /// refinement level present in the file.
    #[must_use]
    pub fn level_bboxes(&self) -> BTreeMap<i32, [f64; 6]> {
        let mut boxes: BTreeMap<i32, [f64; 6]> = BTreeMap::new();
        for b in 0..self.num_mesh_blocks {
            let lev = self.levels[b];
            let bx = [
                self.x1f[[b, 0]],
                self.x1f[[b, self.block_size[0]]],
                self.x2f[[b, 0]],
                self.x2f[[b, self.block_size[1]]],
                self.x3f[[b, 0]],
                self.x3f[[b, self.block_size[2]]],
            ];
            boxes
                .entry(lev)
                .and_modify(|cur| {
                    cur[0] = cur[0].min(bx[0]);
                    cur[1] = cur[1].max(bx[1]);
                    cur[2] = cur[2].min(bx[2]);
                    cur[3] = cur[3].max(bx[3]);
                    cur[4] = cur[4].min(bx[4]);
                    cur[5] = cur[5].max(bx[5]);
                })
                .or_insert(bx);
        }
        boxes
    }

    fn locate_variable(&self, var: &str) -> Result<(&str, usize)> {
        let mut offset = 0usize;
        for (ds_name, &count) in self.dataset_names.iter().zip(self.num_variables.iter()) {
            let end = offset + count;
            if let Some(pos) = self.variable_names[offset..end]
                .iter()
                .position(|name| name == var)
            {
                return Ok((ds_name.as_str(), pos));
            }
            offset = end;
        }
        Err(RheoError::parse(
            &self.path,
            format!("variable '{var}' not mapped to any dataset"),
        ))
    }

    fn build_axis_coords(&self, axis: usize, nx: usize, level: i32) -> Result<(RVector, RVector)> {
        let faces = if nx == 1 {
            let xf = match axis {
                0 => &self.x1f,
                1 => &self.x2f,
                _ => &self.x3f,
            };
            RVector::from_vec(vec![xf[[0, 0]], xf[[0, 1]]])
        } else {
            let [xmin, xmax, xrat_root] = self.root_grid_x[axis];
            if (xrat_root - 1.0).abs() < 1e-14 {
                RVector::linspace(xmin, xmax, nx + 1)
            } else if xrat_root > 0.0 {
                let xrat = xrat_root.powf(
                    1.0 / f64::from(1i32 << u32::try_from(level).expect("nonnegative level")),
                );
                let denom = 1.0 - xrat.powi(i32::try_from(nx).expect("nx fits i32"));
                RVector::from_shape_fn(nx + 1, |i| {
                    let num = 1.0 - xrat.powi(i32::try_from(i).expect("i fits i32"));
                    xmin + (num / denom) * (xmax - xmin)
                })
            } else {
                return Err(RheoError::UnsupportedFormat(format!(
                    "user-defined non-uniform coordinate spacing (xrat={xrat_root}) on axis {}",
                    axis + 1
                )));
            }
        };

        let centers = RVector::from_shape_fn(nx, |i| {
            volume_center(self.coordinates, axis, faces[i], faces[i + 1])
        });
        Ok((faces, centers))
    }
}

fn parse_coordinates(name: &str) -> Option<CoordinateSystem> {
    match name.trim().to_ascii_lowercase().as_str() {
        "cartesian" => Some(CoordinateSystem::Cartesian),
        "cylindrical" => Some(CoordinateSystem::Cylindrical),
        "spherical_polar" | "spherical" => Some(CoordinateSystem::Spherical),
        _ => None,
    }
}

fn volume_center(coords: Option<CoordinateSystem>, axis: usize, xm: f64, xp: f64) -> f64 {
    match (coords, axis) {
        (Some(CoordinateSystem::Cylindrical), 0) => {
            (2.0 / 3.0) * (xp.powi(3) - xm.powi(3)) / (xp.powi(2) - xm.powi(2))
        }
        (Some(CoordinateSystem::Spherical), 0) => {
            0.75 * (xp.powi(4) - xm.powi(4)) / (xp.powi(3) - xm.powi(3))
        }
        (Some(CoordinateSystem::Spherical), 1) => {
            let (sm, cm) = xm.sin_cos();
            let (sp, cp) = xp.sin_cos();
            (sp - xp * cp - sm + xm * cm) / (cm - cp)
        }
        _ => f64::midpoint(xm, xp),
    }
}

fn cell_volume(
    coords: Option<CoordinateSystem>,
    x1: (f64, f64),
    x2: (f64, f64),
    x3: (f64, f64),
    active: [bool; 3],
) -> f64 {
    let f1 = if active[0] {
        match coords {
            Some(CoordinateSystem::Cylindrical) => (x1.1.powi(2) - x1.0.powi(2)).abs(),
            Some(CoordinateSystem::Spherical) => (x1.1.powi(3) - x1.0.powi(3)).abs(),
            _ => (x1.1 - x1.0).abs(),
        }
    } else {
        1.0
    };
    let f2 = if active[1] {
        match coords {
            Some(CoordinateSystem::Spherical) => (x2.0.cos() - x2.1.cos()).abs(),
            _ => (x2.1 - x2.0).abs(),
        }
    } else {
        1.0
    };
    let f3 = if active[2] { (x3.1 - x3.0).abs() } else { 1.0 };
    f1 * f2 * f3
}

fn read_attr_f64(file: &hdf5::File, name: &str) -> Result<f64> {
    Ok(file.attr(name)?.read_scalar::<f64>()?)
}

fn read_attr_i64(file: &hdf5::File, name: &str) -> Result<i64> {
    Ok(file.attr(name)?.read_scalar::<i64>()?)
}

fn read_attr_i64_opt(file: &hdf5::File, name: &str) -> Option<i64> {
    file.attr(name).ok()?.read_scalar::<i64>().ok()
}

fn read_attr_usize3(file: &hdf5::File, name: &str) -> Result<[usize; 3]> {
    let raw = file.attr(name)?.read_raw::<i64>()?;
    if raw.len() != 3 {
        return Err(RheoError::InvalidDimensions {
            context: format!("HDF5 attribute '{name}'"),
            expected: 3,
            actual: raw.len(),
        });
    }
    let a =
        usize::try_from(raw[0]).map_err(|_| RheoError::parse_msg(format!("negative {name}")))?;
    let b =
        usize::try_from(raw[1]).map_err(|_| RheoError::parse_msg(format!("negative {name}")))?;
    let c =
        usize::try_from(raw[2]).map_err(|_| RheoError::parse_msg(format!("negative {name}")))?;
    Ok([a, b, c])
}

fn read_attr_f64_3(file: &hdf5::File, name: &str) -> Result<[f64; 3]> {
    let raw = file.attr(name)?.read_raw::<f64>()?;
    if raw.len() != 3 {
        return Err(RheoError::InvalidDimensions {
            context: format!("HDF5 attribute '{name}'"),
            expected: 3,
            actual: raw.len(),
        });
    }
    Ok([raw[0], raw[1], raw[2]])
}

fn read_attr_string(file: &hdf5::File, name: &str) -> Result<String> {
    let attr = file.attr(name)?;
    let desc = attr.dtype()?.to_descriptor()?;
    let text = match desc {
        TypeDescriptor::FixedAscii(_) => {
            attr.read_scalar::<FixedAscii<256>>()?.as_str().to_string()
        }
        TypeDescriptor::FixedUnicode(_) => attr
            .read_scalar::<FixedUnicode<256>>()?
            .as_str()
            .to_string(),
        TypeDescriptor::VarLenAscii => attr.read_scalar::<VarLenAscii>()?.as_str().to_string(),
        TypeDescriptor::VarLenUnicode => attr.read_scalar::<VarLenUnicode>()?.as_str().to_string(),
        other => {
            return Err(RheoError::UnsupportedFormat(format!(
                "unsupported HDF5 string attribute '{name}' type: {other:?}"
            )));
        }
    };
    Ok(text)
}

fn read_attr_string_vec(file: &hdf5::File, name: &str) -> Result<Vec<String>> {
    let attr = file.attr(name)?;
    let desc = attr.dtype()?.to_descriptor()?;
    let items = match desc {
        TypeDescriptor::FixedAscii(_) => attr
            .read_raw::<FixedAscii<256>>()?
            .into_iter()
            .map(|s| s.as_str().to_string())
            .collect(),
        TypeDescriptor::FixedUnicode(_) => attr
            .read_raw::<FixedUnicode<256>>()?
            .into_iter()
            .map(|s| s.as_str().to_string())
            .collect(),
        TypeDescriptor::VarLenAscii => attr
            .read_raw::<VarLenAscii>()?
            .into_iter()
            .map(|s| s.as_str().to_string())
            .collect(),
        TypeDescriptor::VarLenUnicode => attr
            .read_raw::<VarLenUnicode>()?
            .into_iter()
            .map(|s| s.as_str().to_string())
            .collect(),
        other => {
            return Err(RheoError::UnsupportedFormat(format!(
                "unsupported HDF5 string array attribute '{name}' type: {other:?}"
            )));
        }
    };
    Ok(items)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::str::FromStr;
    use std::time::SystemTime;
    use std::time::UNIX_EPOCH;

    use hdf5_metno as hdf5;
    use hdf5_metno::types::{FixedAscii, VarLenUnicode};
    use ndarray::{Array2, Array5};

    use super::Athdf;
    use crate::units::CoordinateSystem;

    fn temp_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("rheo_athdf_{tag}_{nanos}.athdf"))
    }

    #[allow(clippy::too_many_lines)]
    fn write_synthetic_smr_athdf(path: &std::path::Path) {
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
            #[allow(clippy::cast_precision_loss)]
            let (x0, y0) = (
                locs[[b, 0]] as f64 * 2.0 * dx,
                locs[[b, 1]] as f64 * 2.0 * dx,
            );
            for i in 0..3 {
                #[allow(clippy::cast_precision_loss)]
                let step = i as f64 * dx;
                x1f[[b, i]] = x0 + step;
                x2f[[b, i]] = y0 + step;
            }
            for i in 0..2 {
                #[allow(clippy::cast_precision_loss)]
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
}
