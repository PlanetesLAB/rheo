//! Parser for `RAMSES` `sink_XXXXX.csv` sink particle tables.

use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use crate::error::Result;
use crate::error::RheoError;

/// A protostellar or gravitating sink particle parsed from `sink_XXXXX.csv`.
///
/// Quantities are stored in `RAMSES` code units (multiply by [`crate::UnitScale`]
/// from [`crate::ramses::Info::unit_scale`] to convert to CGS).
#[derive(Debug, Clone, PartialEq)]
pub struct Sink {
    /// Unique sink particle identifier.
    pub id: i64,
    /// Sink mass in code mass units.
    pub mass: f64,
    /// Sink position `[x, y, z]` in code length units.
    pub position: [f64; 3],
    /// Sink velocity `[vx, vy, vz]` in code velocity units.
    pub velocity: [f64; 3],
    /// Sink angular momentum `[lx, ly, lz]` in code units.
    pub angular_momentum: [f64; 3],
    /// Formation time in code time units.
    pub formation_time: f64,
    /// Instantaneous accretion rate in code mass/time units.
    pub accretion_rate: f64,
    /// Accreted mass over the last coarse step.
    pub delta_mass: f64,
    /// Local gas density around the sink.
    pub rho_gas: f64,
    /// Local gas squared sound speed $c_s^2$.
    pub cs2_gas: f64,
    /// Local gas thermal energy.
    pub etherm_gas: f64,
    /// Local gas velocity `[vx, vy, vz]`.
    pub vel_gas: [f64; 3],
    /// AMR refinement level at which the sink is integrated, if present.
    pub level: Option<i64>,
}

impl Sink {
    /// Load all sink particles from a `sink_XXXXX.csv` file.
    ///
    /// # Errors
    /// Returns [`RheoError::MissingFile`] if `path` does not exist,
    /// [`RheoError::Io`] on I/O failure, or [`RheoError::Parse`] on malformed rows.
    pub fn from_csv_file(path: impl AsRef<Path>) -> Result<Vec<Self>> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|err| {
            if err.kind() == ErrorKind::NotFound {
                RheoError::MissingFile(path.to_path_buf())
            } else {
                RheoError::io(path, err)
            }
        })?;
        Self::parse_csv(&text).map_err(|err| match err {
            RheoError::Parse { message, .. } => RheoError::parse(path, message),
            other => other,
        })
    }

    /// Parse `sink_XXXXX.csv` text into a list of [`Sink`] records.
    ///
    /// # Errors
    /// Returns [`RheoError::Parse`] if a data row has fewer than 12 columns or
    /// contains unparseable numbers.
    pub fn parse_csv(text: &str) -> Result<Vec<Self>> {
        let mut sinks = Vec::new();
        for (line_no, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = line.split(',').map(str::trim).collect();
            if cols.len() < 12 {
                return Err(RheoError::parse_msg(format!(
                    "line {}: expected at least 12 columns in sink CSV, found {}",
                    line_no + 1,
                    cols.len()
                )));
            }
            let parse_i = |idx: usize| -> Result<i64> {
                cols[idx].parse::<i64>().map_err(|_| {
                    RheoError::parse_msg(format!(
                        "line {}: invalid integer '{}'",
                        line_no + 1,
                        cols[idx]
                    ))
                })
            };
            let parse_f = |idx: usize| -> Result<f64> {
                cols[idx].parse::<f64>().map_err(|_| {
                    RheoError::parse_msg(format!(
                        "line {}: invalid float '{}'",
                        line_no + 1,
                        cols[idx]
                    ))
                })
            };
            let opt_f = |idx: usize| -> Result<f64> {
                if idx < cols.len() {
                    parse_f(idx)
                } else {
                    Ok(0.0)
                }
            };

            let level = if cols.len() >= 23 {
                Some(parse_i(22)?)
            } else {
                None
            };

            sinks.push(Self {
                id: parse_i(0)?,
                mass: parse_f(1)?,
                position: [parse_f(2)?, parse_f(3)?, parse_f(4)?],
                velocity: [parse_f(5)?, parse_f(6)?, parse_f(7)?],
                angular_momentum: [parse_f(8)?, parse_f(9)?, parse_f(10)?],
                formation_time: parse_f(11)?,
                accretion_rate: opt_f(12)?,
                delta_mass: opt_f(13)?,
                rho_gas: opt_f(14)?,
                cs2_gas: opt_f(15)?,
                etherm_gas: opt_f(16)?,
                vel_gas: [opt_f(17)?, opt_f(18)?, opt_f(19)?],
                level,
            });
        }
        Ok(sinks)
    }
}

#[cfg(test)]
mod tests {
    use super::Sink;

    #[test]
    fn parses_standard_sink_csv() {
        let csv = "\
 # id,msink,x,y,z,vx,vy,vz,lx,ly,lz,tform,acc_rate,del_mass,rho_gas,cs**2,etherm,vx_gas,vy_gas,vz_gas,mbh,dmfsink,level
 # 1,m,l,l,l,l t**-1,l t**-1,l t**-1,m l**2 t**-1,m l**2 t**-1,m l**2 t**-1,t,m t**-1,m,m l**-3,l**2 t**-2,m l**2 t**-2,l t**-1,l t**-1,l t**-1,m,m,1
         1, 1.0000000000000000E+00, 5.0E-01, 5.0E-01, 5.0E-01, 1.0E-02, -2.0E-02, 3.0E-02, 0.0, 0.0, 1.0, 1.0E-01, 1.0E-05, 1.0E-07, 1.0E+02, 4.0E-02, 6.0E-02, 0.0, 0.0, 0.0, 0.0, 0.0,        12
";
        let sinks = Sink::parse_csv(csv).unwrap();
        assert_eq!(sinks.len(), 1);
        assert_eq!(sinks[0].id, 1);
        assert!((sinks[0].mass - 1.0).abs() < 1e-15);
        assert!((sinks[0].position[0] - 0.5).abs() < 1e-15);
        assert!((sinks[0].velocity[1] + 0.02).abs() < 1e-15);
        assert_eq!(sinks[0].level, Some(12));
    }
}
