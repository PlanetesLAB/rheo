//! Parsers for `RAMSES` `info_XXXXX.txt` and `hydro_file_descriptor.txt` metadata files.

use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use crate::error::Result;
use crate::error::RheoError;
use crate::units::UnitScale;

/// Run and unit metadata parsed from a `RAMSES` `info_XXXXX.txt` file.
#[derive(Debug, Clone, PartialEq)]
pub struct Info {
    /// Number of MPI domains (`ncpu`).
    pub ncpu: usize,
    /// Number of spatial dimensions (`ndim`, typically `3`).
    pub ndim: usize,
    /// Coarse base AMR level (`levelmin`).
    pub levelmin: usize,
    /// Maximum AMR level (`levelmax`).
    pub levelmax: usize,
    /// Maximum number of octs per MPI rank (`ngridmax`).
    pub ngridmax: usize,
    /// Coarse time-step counter (`nstep_coarse`).
    pub nstep_coarse: usize,
    /// Physical box length in code units (`boxlen`).
    pub boxlen: f64,
    /// Simulation time in code units (`time`).
    pub time: f64,
    /// Cosmological expansion factor (`aexp`, `1.0` for non-cosmological runs).
    pub aexp: f64,
    /// Hubble parameter $H_0$ in $\mathrm{km\thinspace s^{-1}\thinspace Mpc^{-1}}$.
    pub h0: f64,
    /// Matter density parameter $\Omega_m$.
    pub omega_m: f64,
    /// Dark energy density parameter $\Omega_\Lambda$.
    pub omega_l: f64,
    /// Curvature density parameter $\Omega_k$.
    pub omega_k: f64,
    /// Baryon density parameter $\Omega_b$.
    pub omega_b: f64,
    /// Code length unit in $\mathrm{cm}$ (`unit_l`).
    pub unit_l: f64,
    /// Code mass-density unit in $\mathrm{g\thinspace cm^{-3}}$ (`unit_d`).
    pub unit_d: f64,
    /// Code time unit in $\mathrm{s}$ (`unit_t`).
    pub unit_t: f64,
    /// Space-filling curve / domain decomposition type (e.g., `"hilbert"`, `"bisection"`).
    pub ordering: String,
}

impl Info {
    /// Load and parse an `info_XXXXX.txt` file from disk.
    ///
    /// # Errors
    /// Returns [`RheoError::MissingFile`] if `path` does not exist,
    /// [`RheoError::Io`] on I/O failure, or [`RheoError::Parse`] if required keys are missing.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|err| {
            if err.kind() == ErrorKind::NotFound {
                RheoError::MissingFile(path.to_path_buf())
            } else {
                RheoError::io(path, err)
            }
        })?;
        Self::parse(&text).map_err(|err| match err {
            RheoError::Parse { message, .. } => RheoError::parse(path, message),
            other => other,
        })
    }

    /// Parse the contents of a `RAMSES` `info_XXXXX.txt` file.
    ///
    /// # Errors
    /// Returns [`RheoError::Parse`] if required metadata fields are absent or unparseable.
    pub fn parse(text: &str) -> Result<Self> {
        let mut map = BTreeMap::new();
        for line in text.lines() {
            if let Some((key, val)) = line.split_once('=') {
                let k = key.trim().to_ascii_lowercase();
                let v = val.trim().to_string();
                if !k.is_empty() && !v.is_empty() {
                    map.insert(k, v);
                }
            }
        }

        let req_usize = |k: &str| -> Result<usize> {
            let raw = map.get(k).ok_or_else(|| {
                RheoError::parse_msg(format!("missing '{k}' in RAMSES info file"))
            })?;
            raw.parse::<usize>()
                .map_err(|_| RheoError::parse_msg(format!("invalid integer '{raw}' for '{k}'")))
        };
        let req_f64 = |k: &str| -> Result<f64> {
            let raw = map.get(k).ok_or_else(|| {
                RheoError::parse_msg(format!("missing '{k}' in RAMSES info file"))
            })?;
            raw.parse::<f64>()
                .map_err(|_| RheoError::parse_msg(format!("invalid float '{raw}' for '{k}'")))
        };

        Ok(Self {
            ncpu: req_usize("ncpu")?,
            ndim: req_usize("ndim")?,
            levelmin: req_usize("levelmin")?,
            levelmax: req_usize("levelmax")?,
            ngridmax: req_usize("ngridmax")?,
            nstep_coarse: req_usize("nstep_coarse")?,
            boxlen: req_f64("boxlen")?,
            time: req_f64("time")?,
            aexp: req_f64("aexp")?,
            h0: req_f64("h0")?,
            omega_m: req_f64("omega_m")?,
            omega_l: req_f64("omega_l")?,
            omega_k: req_f64("omega_k")?,
            omega_b: req_f64("omega_b")?,
            unit_l: req_f64("unit_l")?,
            unit_d: req_f64("unit_d")?,
            unit_t: req_f64("unit_t")?,
            ordering: map
                .get("ordering type")
                .cloned()
                .unwrap_or_else(|| "hilbert".to_string()),
        })
    }

    /// Construct a CGS [`UnitScale`] from `unit_l`, `unit_d`, and `unit_t`.
    ///
    /// # Errors
    /// Returns [`RheoError::InvalidUnitScale`] if any unit factor is not positive and finite.
    pub fn unit_scale(&self) -> Result<UnitScale> {
        UnitScale::from_length_density_time(self.unit_l, self.unit_d, self.unit_t)
    }
}

/// Parse variable names from `hydro_file_descriptor.txt`.
///
/// Supports both modern comma-separated descriptors (`1, density, d`) and legacy
/// `variable # 1: density` lines.
#[must_use]
pub fn parse_hydro_descriptor(text: &str) -> Vec<String> {
    let mut vars = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.contains(',') {
            let parts: Vec<&str> = line.split(',').map(str::trim).collect();
            if parts.len() >= 2 && parts[0].parse::<usize>().is_ok() && !parts[1].is_empty() {
                vars.push(parts[1].to_string());
            }
        } else if let Some((_, rhs)) = line.split_once(':') {
            let name = rhs.trim();
            if !name.is_empty() && !line.starts_with("nvar") {
                vars.push(name.to_string());
            }
        }
    }
    vars
}

/// Fallback hydro variable names when `hydro_file_descriptor.txt` is absent.
pub(crate) fn default_hydro_variable_names(ndim: usize, nvar: usize) -> Vec<String> {
    let mut names = Vec::with_capacity(nvar);
    if nvar == 0 {
        return names;
    }
    names.push("density".to_string());
    let vel_axes = ["velocity_x", "velocity_y", "velocity_z"];
    for axis in vel_axes.iter().take(ndim) {
        if names.len() < nvar {
            names.push((*axis).to_string());
        }
    }
    if names.len() < nvar {
        names.push("pressure".to_string());
    }
    let mut scalar_idx = 1usize;
    while names.len() < nvar {
        names.push(format!("scalar_{scalar_idx:02}"));
        scalar_idx += 1;
    }
    names
}
