//! Reader for `FARGO3D` simulation outputs.
//!
//! # Grid and array layout
//!
//! `FARGO3D` writes binary field files (`<field><N>.dat`) as flat little-endian
//! arrays with $x$ varying fastest, then $y$, then $z$. Returned [`RTensor`]
//! fields therefore have shape `(nz, ny, nx)` so indexing `field[[k, j, i]]`
//! matches the on-disk layout without transposing.
//!
//! Coordinate axis meanings follow `FARGO3D` conventions:
//! - [`CoordinateSystem::Cartesian`]: $(x, y, z)$
//! - [`CoordinateSystem::Cylindrical`]: $(\phi, R, z)$
//! - [`CoordinateSystem::Spherical`]: $(\phi, r, \theta)$, where $\theta$ is colatitude.
//!
//! # Ghost cells
//!
//! `domain_x.dat`, `domain_y.dat`, and `domain_z.dat` store cell interfaces
//! including ghost layers (`NGHX`, `NGHY`, `NGHZ`), whereas binary field dumps
//! store only the active $N_x \times N_y \times N_z$ domain. [`Grid`] strips
//! ghost interfaces automatically so `x_edges`, `y_edges`, and `z_edges` have
//! lengths $N_x + 1$, $N_y + 1$, and $N_z + 1$.

pub mod par;
pub mod summary;

use std::collections::BTreeSet;
use std::fs;
use std::fs::File;
use std::io;
use std::io::Read;
use std::path::{Path, PathBuf};

use planetes_ext::types::{RTensor, RVector};

use crate::error::Result;
use crate::error::RheoError;
use crate::units::CoordinateSystem;
use crate::units::UnitScale;

pub use par::Parameters;
pub use summary::Summary;

/// Floating-point storage precision of `FARGO3D` binary field files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Precision {
    /// 32-bit IEEE 754 float (`-DFLOAT` / `REALTYPE float32`).
    F32,
    /// 64-bit IEEE 754 float (default / `REALTYPE float64`).
    F64,
}

impl Precision {
    /// Size of one element in bytes.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

/// Active computational mesh parsed from `variables.par` and `domain_{x,y,z}.dat`.
#[derive(Debug, Clone)]
pub struct Grid {
    /// Coordinate geometry of the simulation.
    pub coordinates: CoordinateSystem,
    /// Active cell counts `(nx, ny, nz)`.
    pub shape: (usize, usize, usize),
    /// Ghost layer counts `(nghx, nghy, nghz)` stripped from the domain files.
    pub ghosts: (usize, usize, usize),
    /// Active cell interfaces along $x$ (length $N_x + 1$).
    pub x_edges: RVector,
    /// Active cell interfaces along $y$ (length $N_y + 1$).
    pub y_edges: RVector,
    /// Active cell interfaces along $z$ (length $N_z + 1$).
    pub z_edges: RVector,
}

impl Grid {
    /// Total number of active cells $N_x N_y N_z$.
    #[must_use]
    pub const fn n_cells(&self) -> usize {
        self.shape.0 * self.shape.1 * self.shape.2
    }

    /// Array shape `(nz, ny, nx)` of 3D fields returned by [`Snapshot::read_field`].
    #[must_use]
    pub const fn array_shape(&self) -> (usize, usize, usize) {
        (self.shape.2, self.shape.1, self.shape.0)
    }

    /// Active cell centers along $x$, computed as arithmetic midpoints of `x_edges`.
    #[must_use]
    pub fn x_centers(&self) -> RVector {
        midpoints(&self.x_edges)
    }

    /// Active cell centers along $y$, computed as arithmetic midpoints of `y_edges`.
    #[must_use]
    pub fn y_centers(&self) -> RVector {
        midpoints(&self.y_edges)
    }

    /// Active cell centers along $z$, computed as arithmetic midpoints of `z_edges`.
    #[must_use]
    pub fn z_centers(&self) -> RVector {
        midpoints(&self.z_edges)
    }

    /// Cell widths $\Delta x_i = x_{i+1/2} - x_{i-1/2}$ along $x$.
    #[must_use]
    pub fn dx(&self) -> RVector {
        widths(&self.x_edges)
    }

    /// Cell widths $\Delta y_j = y_{j+1/2} - y_{j-1/2}$ along $y$.
    #[must_use]
    pub fn dy(&self) -> RVector {
        widths(&self.y_edges)
    }

    /// Cell widths $\Delta z_k = z_{k+1/2} - z_{k-1/2}$ along $z$.
    #[must_use]
    pub fn dz(&self) -> RVector {
        widths(&self.z_edges)
    }
}

/// Handle to a `FARGO3D` output directory.
#[derive(Debug, Clone)]
pub struct Simulation {
    dir: PathBuf,
    params: Parameters,
    grid: Grid,
    precision: Option<Precision>,
    snapshots: Vec<usize>,
    fields: Vec<String>,
    summary: Option<Summary>,
}

impl Simulation {
    /// Open a `FARGO3D` output directory, parsing `variables.par`, `domain_{x,y,z}.dat`,
    /// available snapshot indices, field prefixes, and compile-time metadata from the
    /// earliest available `summary<N>.dat` if present.
    ///
    /// # Errors
    /// Returns an error if `variables.par` or required domain files are missing,
    /// unreadable, or inconsistent with the grid dimensions.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let params = Parameters::from_file(dir.join("variables.par"))?;

        let (snapshots, fields, first_summary_idx) = scan_directory(&dir)?;
        let summary = match first_summary_idx {
            Some(idx) => Some(Summary::from_file(dir.join(format!("summary{idx}.dat")))?),
            None => None,
        };

        let nx = params.require_usize("NX")?;
        let ny = params.require_usize("NY")?;
        let nz = params.require_usize("NZ")?;
        let coordinates = resolve_coordinates(&params, summary.as_ref())?;
        let expected_ghosts = summary.as_ref().and_then(|s| s.ghosts);

        let (x_edges, ghost_x) = load_axis_edges(
            &dir.join("domain_x.dat"),
            nx,
            expected_ghosts.map(|g| g[0]),
            params.get_f64("XMIN")?,
            params.get_f64("XMAX")?,
            "domain_x.dat",
        )?;
        let (y_edges, ghost_y) = load_axis_edges(
            &dir.join("domain_y.dat"),
            ny,
            expected_ghosts.map(|g| g[1]),
            params.get_f64("YMIN")?,
            params.get_f64("YMAX")?,
            "domain_y.dat",
        )?;
        let (z_edges, ghost_z) = load_axis_edges(
            &dir.join("domain_z.dat"),
            nz,
            expected_ghosts.map(|g| g[2]),
            params.get_f64("ZMIN")?,
            params.get_f64("ZMAX")?,
            "domain_z.dat",
        )?;

        let grid = Grid {
            coordinates,
            shape: (nx, ny, nz),
            ghosts: (ghost_x, ghost_y, ghost_z),
            x_edges,
            y_edges,
            z_edges,
        };
        let precision = resolve_precision(&params, summary.as_ref())?;

        Ok(Self {
            dir,
            params,
            grid,
            precision,
            snapshots,
            fields,
            summary,
        })
    }

    /// Output directory path.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Parsed `variables.par` runtime parameters.
    #[must_use]
    pub fn params(&self) -> &Parameters {
        &self.params
    }

    /// Active computational mesh.
    #[must_use]
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// Configured binary precision, if declared in `variables.par` or `summary<N>.dat`.
    /// When `None`, precision is inferred from each binary file's byte length.
    #[must_use]
    pub const fn precision(&self) -> Option<Precision> {
        self.precision
    }

    /// Sorted list of snapshot indices discovered in the output directory.
    #[must_use]
    pub fn snapshots(&self) -> &[usize] {
        &self.snapshots
    }

    /// Sorted list of field prefixes discovered in the output directory
    /// (e.g., `"gasdens"`, `"gasenergy"`, `"gasvx"`, `"gasvy"`, `"gasvz"`).
    #[must_use]
    pub fn fields(&self) -> &[String] {
        &self.fields
    }

    /// Compile-time metadata parsed from the earliest available `summary<N>.dat`, if any.
    #[must_use]
    pub fn summary(&self) -> Option<&Summary> {
        self.summary.as_ref()
    }

    /// Returns `true` if `summary<N>.dat` reports compilation with `-DCGS`.
    #[must_use]
    pub fn is_cgs(&self) -> bool {
        self.summary.as_ref().is_some_and(Summary::is_cgs)
    }

    /// Returns `true` if `summary<N>.dat` reports compilation with `-DISOTHERMAL`.
    ///
    /// Under `-DISOTHERMAL`, `gasenergy<N>.dat` stores the isothermal sound speed $c_s$
    /// rather than internal energy density.
    #[must_use]
    pub fn is_isothermal(&self) -> bool {
        self.summary.as_ref().is_some_and(Summary::is_isothermal)
    }

    /// Returns `Some(UnitScale::cgs())` if the simulation was compiled with `-DCGS`,
    /// or `None` when code-unit scaling must be supplied by the caller.
    #[must_use]
    pub fn default_unit_scale(&self) -> Option<UnitScale> {
        self.is_cgs().then(UnitScale::cgs)
    }

    /// Open a lightweight handle for snapshot `index` without loading binary field data.
    ///
    /// If `summary<index>.dat` exists, it is parsed to obtain the exact output time;
    /// otherwise the time is estimated as `index * DT * NINTERM` from `variables.par`.
    ///
    /// # Errors
    /// Returns an error if `summary<index>.dat` exists but cannot be read, or if `DT` /
    /// `NINTERM` in `variables.par` cannot be parsed.
    pub fn snapshot(&self, index: usize) -> Result<Snapshot<'_>> {
        let summary_path = self.dir.join(format!("summary{index}.dat"));
        let summary = if summary_path.is_file() {
            Some(Summary::from_file(&summary_path)?)
        } else {
            None
        };
        let time = match summary.as_ref().and_then(|s| s.time) {
            Some(t) => Some(t),
            None => estimate_snapshot_time(&self.params, index)?,
        };
        Ok(Snapshot {
            sim: self,
            index,
            summary,
            time,
        })
    }

    /// Read a binary field `<field><index>.dat` directly into an [`RTensor`] of shape
    /// `(nz, ny, nx)` in the simulation's native units.
    ///
    /// # Errors
    /// Returns [`RheoError::MissingFile`] if the field file does not exist,
    /// [`RheoError::InvalidDimensions`] if its byte length does not match the grid,
    /// or [`RheoError::Io`] on I/O failure.
    pub fn read_field(&self, field: &str, index: usize) -> Result<RTensor> {
        let path = self.dir.join(format!("{field}{index}.dat"));
        read_binary_field(&path, self.grid.array_shape(), self.precision)
    }
}

/// Lightweight handle to a single `FARGO3D` output snapshot.
///
/// Binary fields are loaded lazily on demand so callers only read the arrays they need.
#[derive(Debug, Clone)]
pub struct Snapshot<'a> {
    sim: &'a Simulation,
    index: usize,
    summary: Option<Summary>,
    time: Option<f64>,
}

impl<'a> Snapshot<'a> {
    /// Snapshot output index.
    #[must_use]
    pub const fn index(&self) -> usize {
        self.index
    }

    /// Simulation time in the simulation's native time units.
    #[must_use]
    pub const fn time(&self) -> Option<f64> {
        self.time
    }

    /// Snapshot-specific `summary<N>.dat` metadata, if present.
    #[must_use]
    pub fn summary(&self) -> Option<&Summary> {
        self.summary.as_ref()
    }

    /// Parent [`Simulation`] reference.
    #[must_use]
    pub const fn simulation(&self) -> &'a Simulation {
        self.sim
    }

    /// Active grid reference.
    #[must_use]
    pub fn grid(&self) -> &'a Grid {
        self.sim.grid()
    }

    /// Field prefixes present on disk for this snapshot index.
    #[must_use]
    pub fn available_fields(&self) -> Vec<String> {
        self.sim
            .fields()
            .iter()
            .filter(|field| {
                self.sim
                    .dir()
                    .join(format!("{field}{}.dat", self.index))
                    .is_file()
            })
            .cloned()
            .collect()
    }

    /// Lazily read any `<field><index>.dat` binary array with shape `(nz, ny, nx)`.
    ///
    /// # Errors
    /// Returns an error if the file is missing, unreadable, or has an unexpected byte length.
    pub fn read_field(&self, field: &str) -> Result<RTensor> {
        self.sim.read_field(field, self.index)
    }

    /// Read gas density (`gasdens<index>.dat`).
    ///
    /// # Errors
    /// Propagates errors from [`Self::read_field`].
    pub fn density(&self) -> Result<RTensor> {
        self.read_field("gasdens")
    }

    /// Read gas $x$-velocity (`gasvx<index>.dat`).
    ///
    /// # Errors
    /// Propagates errors from [`Self::read_field`].
    pub fn vx(&self) -> Result<RTensor> {
        self.read_field("gasvx")
    }

    /// Read gas $y$-velocity (`gasvy<index>.dat`).
    ///
    /// # Errors
    /// Propagates errors from [`Self::read_field`].
    pub fn vy(&self) -> Result<RTensor> {
        self.read_field("gasvy")
    }

    /// Read gas $z$-velocity (`gasvz<index>.dat`).
    ///
    /// # Errors
    /// Propagates errors from [`Self::read_field`].
    pub fn vz(&self) -> Result<RTensor> {
        self.read_field("gasvz")
    }

    /// Read gas velocity components `[vx, vy, vz]`.
    ///
    /// # Errors
    /// Propagates errors from [`Self::read_field`].
    pub fn velocity(&self) -> Result<[RTensor; 3]> {
        Ok([self.vx()?, self.vy()?, self.vz()?])
    }

    /// Read gas energy field (`gasenergy<index>.dat`).
    ///
    /// Under `-DISOTHERMAL` this array holds the isothermal sound speed $c_s$;
    /// under adiabatic or polytropic equations of state it holds internal energy density.
    ///
    /// # Errors
    /// Propagates errors from [`Self::read_field`].
    pub fn energy(&self) -> Result<RTensor> {
        self.read_field("gasenergy")
    }

    /// Read density `<fluid>dens<index>.dat` for a named fluid (e.g., `"gas"`, `"dust1"`).
    ///
    /// # Errors
    /// Propagates errors from [`Self::read_field`].
    pub fn fluid_density(&self, fluid: &str) -> Result<RTensor> {
        self.read_field(&format!("{fluid}dens"))
    }

    /// Read velocity components `[vx, vy, vz]` for a named fluid (e.g., `"gas"`, `"dust1"`).
    ///
    /// # Errors
    /// Propagates errors from [`Self::read_field`].
    pub fn fluid_velocity(&self, fluid: &str) -> Result<[RTensor; 3]> {
        Ok([
            self.read_field(&format!("{fluid}vx"))?,
            self.read_field(&format!("{fluid}vy"))?,
            self.read_field(&format!("{fluid}vz"))?,
        ])
    }

    /// Read magnetic field components `[bx, by, bz]`.
    ///
    /// # Errors
    /// Propagates errors from [`Self::read_field`].
    pub fn magnetic_field(&self) -> Result<[RTensor; 3]> {
        Ok([
            self.read_field("bx")?,
            self.read_field("by")?,
            self.read_field("bz")?,
        ])
    }
}

fn midpoints(edges: &RVector) -> RVector {
    let n = edges.len().saturating_sub(1);
    RVector::from_shape_fn(n, |i| f64::midpoint(edges[i], edges[i + 1]))
}

fn widths(edges: &RVector) -> RVector {
    let n = edges.len().saturating_sub(1);
    RVector::from_shape_fn(n, |i| edges[i + 1] - edges[i])
}

fn resolve_coordinates(params: &Parameters, summary: Option<&Summary>) -> Result<CoordinateSystem> {
    if let Some(raw) = params.get("COORDINATES") {
        return match raw.to_ascii_lowercase().as_str() {
            "cartesian" => Ok(CoordinateSystem::Cartesian),
            "cylindrical" => Ok(CoordinateSystem::Cylindrical),
            "spherical" => Ok(CoordinateSystem::Spherical),
            _ => Err(RheoError::UnsupportedCoordinateSystem(raw.to_string())),
        };
    }
    if let Some(s) = summary {
        if s.has_flag("CARTESIAN") {
            return Ok(CoordinateSystem::Cartesian);
        }
        if s.has_flag("CYLINDRICAL") {
            return Ok(CoordinateSystem::Cylindrical);
        }
        if s.has_flag("SPHERICAL") {
            return Ok(CoordinateSystem::Spherical);
        }
    }
    Err(RheoError::parse_msg(
        "could not determine FARGO3D coordinate system from variables.par or summary",
    ))
}

fn resolve_precision(params: &Parameters, summary: Option<&Summary>) -> Result<Option<Precision>> {
    if let Some(raw) = params.get("REALTYPE") {
        return match raw.to_ascii_lowercase().as_str() {
            "float64" | "double" => Ok(Some(Precision::F64)),
            "float32" | "float" => Ok(Some(Precision::F32)),
            _ => Err(RheoError::UnsupportedFormat(format!(
                "unrecognized FARGO3D REALTYPE '{raw}'"
            ))),
        };
    }
    if summary.is_some_and(Summary::is_float32) {
        return Ok(Some(Precision::F32));
    }
    Ok(None)
}

fn estimate_snapshot_time(params: &Parameters, index: usize) -> Result<Option<f64>> {
    let Some(dt) = params.get_f64("DT")? else {
        return Ok(None);
    };
    let ninterm = params.get_usize("NINTERM")?.unwrap_or(1);
    #[allow(clippy::cast_precision_loss)]
    Ok(Some((index * ninterm) as f64 * dt))
}

fn scan_directory(dir: &Path) -> Result<(Vec<usize>, Vec<String>, Option<usize>)> {
    let mut snapshots = BTreeSet::new();
    let mut fields = BTreeSet::new();
    let mut first_summary: Option<usize> = None;

    let read_dir = fs::read_dir(dir).map_err(|err| {
        if err.kind() == io::ErrorKind::NotFound {
            RheoError::MissingFile(dir.to_path_buf())
        } else {
            RheoError::io(dir, err)
        }
    })?;

    for entry in read_dir {
        let entry = entry.map_err(|err| RheoError::io(dir, err))?;
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let Some(stem) = name_str.strip_suffix(".dat") else {
            continue;
        };
        let Some((prefix, index)) = split_prefix_index(stem) else {
            continue;
        };
        if prefix == "summary" {
            snapshots.insert(index);
            first_summary = Some(first_summary.map_or(index, |cur| cur.min(index)));
            continue;
        }
        if is_auxiliary_prefix(prefix) {
            continue;
        }
        snapshots.insert(index);
        fields.insert(prefix.to_string());
    }

    Ok((
        snapshots.into_iter().collect(),
        fields.into_iter().collect(),
        first_summary,
    ))
}

fn split_prefix_index(stem: &str) -> Option<(&str, usize)> {
    let digit_start = stem
        .rfind(|c: char| !c.is_ascii_digit())
        .map_or(0, |i| i + 1);
    if digit_start == 0 || digit_start == stem.len() {
        return None;
    }
    let prefix = &stem[..digit_start];
    let index = stem[digit_start..].parse::<usize>().ok()?;
    Some((prefix, index))
}

fn is_auxiliary_prefix(prefix: &str) -> bool {
    matches!(
        prefix,
        "planet" | "bigplanet" | "orbit" | "tqwk" | "monitor"
    )
}

fn load_axis_edges(
    path: &Path,
    n_active: usize,
    expected_ghost: Option<usize>,
    min_fallback: Option<f64>,
    max_fallback: Option<f64>,
    label: &str,
) -> Result<(RVector, usize)> {
    if !path.is_file() {
        if n_active == 1 {
            let lo = min_fallback.unwrap_or(0.0);
            let hi = max_fallback.unwrap_or(1.0);
            return Ok((RVector::from_vec(vec![lo, hi]), 0));
        }
        return Err(RheoError::MissingFile(path.to_path_buf()));
    }

    let text = fs::read_to_string(path).map_err(|err| RheoError::io(path, err))?;
    let mut raw = Vec::new();
    for (line_no, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = trimmed.parse::<f64>().map_err(|_| {
            RheoError::parse(
                path,
                format!("line {}: invalid float '{trimmed}'", line_no + 1),
            )
        })?;
        raw.push(val);
    }

    let active_edges = n_active + 1;
    if raw.len() < active_edges || !(raw.len() - active_edges).is_multiple_of(2) {
        return Err(RheoError::InvalidDimensions {
            context: label.to_string(),
            expected: active_edges + 2 * expected_ghost.unwrap_or(0),
            actual: raw.len(),
        });
    }

    let inferred_ghost = (raw.len() - active_edges) / 2;
    if let Some(expected) = expected_ghost
        && inferred_ghost != expected
    {
        return Err(RheoError::InvalidDimensions {
            context: format!("{label} (with {expected} ghost cells per side)"),
            expected: active_edges + 2 * expected,
            actual: raw.len(),
        });
    }

    let active = raw[inferred_ghost..inferred_ghost + active_edges].to_vec();
    Ok((RVector::from_vec(active), inferred_ghost))
}

fn read_binary_field(
    path: &Path,
    shape: (usize, usize, usize),
    configured_precision: Option<Precision>,
) -> Result<RTensor> {
    let mut file = File::open(path).map_err(|err| {
        if err.kind() == io::ErrorKind::NotFound {
            RheoError::MissingFile(path.to_path_buf())
        } else {
            RheoError::io(path, err)
        }
    })?;

    let file_len_u64 = file
        .metadata()
        .map_err(|err| RheoError::io(path, err))?
        .len();
    let file_len = usize::try_from(file_len_u64).map_err(|_| RheoError::InvalidDimensions {
        context: path.display().to_string(),
        expected: shape.0 * shape.1 * shape.2 * 8,
        actual: usize::MAX,
    })?;

    let n_cells = shape.0 * shape.1 * shape.2;
    let precision = match configured_precision {
        Some(p) => {
            let expected = n_cells * p.byte_size();
            if file_len != expected {
                return Err(RheoError::InvalidDimensions {
                    context: path.display().to_string(),
                    expected,
                    actual: file_len,
                });
            }
            p
        }
        None => {
            if file_len == n_cells * 8 {
                Precision::F64
            } else if file_len == n_cells * 4 {
                Precision::F32
            } else {
                return Err(RheoError::InvalidDimensions {
                    context: path.display().to_string(),
                    expected: n_cells * 8,
                    actual: file_len,
                });
            }
        }
    };

    let mut values = Vec::with_capacity(n_cells);
    // 1 MiB buffer aligned to both 4- and 8-byte elements avoids duplicating large fields in RAM.
    let mut buf = vec![0u8; 1024 * 1024];
    let elem_size = precision.byte_size();
    let mut remaining = file_len;

    while remaining > 0 {
        let to_read = remaining.min(buf.len());
        file.read_exact(&mut buf[..to_read])
            .map_err(|err| RheoError::io(path, err))?;
        match precision {
            Precision::F64 => {
                for chunk in buf[..to_read].chunks_exact(elem_size) {
                    let bytes: [u8; 8] = chunk.try_into().expect("8-byte chunk");
                    values.push(f64::from_le_bytes(bytes));
                }
            }
            Precision::F32 => {
                for chunk in buf[..to_read].chunks_exact(elem_size) {
                    let bytes: [u8; 4] = chunk.try_into().expect("4-byte chunk");
                    values.push(f64::from(f32::from_le_bytes(bytes)));
                }
            }
        }
        remaining -= to_read;
    }

    Ok(RTensor::from_shape_vec(shape, values)?)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::time::SystemTime;
    use std::time::UNIX_EPOCH;

    use super::Precision;
    use super::Simulation;
    use crate::units::CoordinateSystem;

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
        use std::fmt::Write;

        let mut out = String::new();
        let total = n_active + 2 * ngh;
        for idx in 0..=total {
            #[allow(clippy::cast_precision_loss)]
            let val = (idx as f64 - ngh as f64) * step;
            let _ = writeln!(out, "{val:.17e}");
        }
        fs::write(path, out).unwrap();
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
                    #[allow(clippy::cast_precision_loss)]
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
            #[allow(clippy::cast_precision_loss)]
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

    #[test]
    #[ignore = "requires RHEO_FARGO3D_TEST_DIR pointing to a FARGO3D output directory"]
    fn reads_external_fargo3d_directory() {
        let dir = std::env::var("RHEO_FARGO3D_TEST_DIR")
            .expect("set RHEO_FARGO3D_TEST_DIR to run this test");
        let sim = Simulation::open(&dir).unwrap();
        assert_ne!(sim.snapshots(), []);
        let first = sim.snapshots()[0];
        let snap = sim.snapshot(first).unwrap();
        let dens = snap.density().unwrap();
        assert_eq!(dens.dim(), sim.grid().array_shape());
        assert!(dens.iter().all(|v| v.is_finite() && *v > 0.0));
    }
}
