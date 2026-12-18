//! Reader for `Athena++` `.tab` ASCII tabular dumps.

use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use planetes_ext::types::RTensor;

use crate::error::Result;
use crate::error::RheoError;

/// Parsed `Athena++` `.tab` snapshot.
///
/// All arrays (including cell-center coordinate fields such as `"x1v"`) are stored
/// as 3D [`RTensor`]s of shape `(nk, nj, ni)` with singleton trailing axes padded
/// to length `1` for 1D and 2D tables.
#[derive(Debug, Clone)]
pub struct Tab {
    /// Simulation time from the file header.
    pub time: f64,
    /// Cycle number from the file header.
    pub cycle: i64,
    /// Variable group label from the header (e.g., `"prim"`, `"cons"`).
    pub variables: String,
    /// Dimensionality of the table (`1`, `2`, or `3`).
    pub dimensions: usize,
    /// Named coordinate and field arrays with shape `(nk, nj, ni)`.
    pub fields: BTreeMap<String, RTensor>,
}

impl Tab {
    /// Load and parse an `Athena++` `.tab` file from disk.
    ///
    /// # Errors
    /// Returns [`RheoError::MissingFile`] if `path` does not exist,
    /// [`RheoError::Io`] on I/O failure, or [`RheoError::Parse`] on malformed content.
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

    /// Parse `.tab` text.
    ///
    /// # Errors
    /// Returns [`RheoError::Parse`] or [`RheoError::InvalidDimensions`] if the
    /// headers or grid rows are malformed.
    pub fn parse(text: &str) -> Result<Self> {
        let mut lines = text.lines();
        let meta_line = lines
            .next()
            .ok_or_else(|| RheoError::parse_msg("empty .tab file"))?;
        let (time, cycle, variables) = parse_meta_line(meta_line)?;

        let col_line = lines
            .next()
            .ok_or_else(|| RheoError::parse_msg("missing column heading line in .tab file"))?;
        let raw_headings: Vec<&str> = col_line
            .trim_start_matches('#')
            .split_whitespace()
            .collect();
        let (dimensions, headings) = parse_tab_headings(&raw_headings)?;
        let n_entries = headings.len();

        let mut i_bounds: Option<(i64, i64)> = None;
        let mut j_bounds: Option<(i64, i64)> = None;
        let mut k_bounds: Option<(i64, i64)> = None;
        let mut rows: Vec<Vec<f64>> = Vec::new();

        for (line_idx, raw_line) in lines.enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let tokens: Vec<&str> = line.split_whitespace().collect();
            let expected_tokens = n_entries + dimensions;
            if tokens.len() != expected_tokens {
                return Err(RheoError::InvalidDimensions {
                    context: format!("line {} of .tab", line_idx + 3),
                    expected: expected_tokens,
                    actual: tokens.len(),
                });
            }

            let parse_idx = |pos: usize| -> Result<i64> {
                tokens[pos].parse::<i64>().map_err(|_| {
                    RheoError::parse_msg(format!(
                        "line {}: invalid index '{}'",
                        line_idx + 3,
                        tokens[pos]
                    ))
                })
            };

            let i_val = parse_idx(0)?;
            update_bounds(&mut i_bounds, i_val);
            if dimensions >= 2 {
                let j_val = parse_idx(2)?;
                update_bounds(&mut j_bounds, j_val);
            }
            if dimensions == 3 {
                let k_val = parse_idx(4)?;
                update_bounds(&mut k_bounds, k_val);
            }

            let mut values = Vec::with_capacity(n_entries);
            let value_positions: Vec<usize> = match dimensions {
                1 => (1..tokens.len()).collect(),
                2 => std::iter::once(1).chain(3..tokens.len()).collect(),
                3 => [1, 3].into_iter().chain(5..tokens.len()).collect(),
                _ => unreachable!(),
            };
            for pos in value_positions {
                let v = tokens[pos].parse::<f64>().map_err(|_| {
                    RheoError::parse_msg(format!(
                        "line {}: invalid float '{}'",
                        line_idx + 3,
                        tokens[pos]
                    ))
                })?;
                values.push(v);
            }
            rows.push(values);
        }

        let ni = span(i_bounds)?;
        let nj = if dimensions >= 2 { span(j_bounds)? } else { 1 };
        let nk = if dimensions == 3 { span(k_bounds)? } else { 1 };
        let n_cells = nk * nj * ni;
        if rows.len() != n_cells {
            return Err(RheoError::InvalidDimensions {
                context: ".tab cell count".to_string(),
                expected: n_cells,
                actual: rows.len(),
            });
        }

        let mut fields = BTreeMap::new();
        for (col_idx, name) in headings.into_iter().enumerate() {
            let mut flat = Vec::with_capacity(n_cells);
            for row in &rows {
                flat.push(row[col_idx]);
            }
            fields.insert(name, RTensor::from_shape_vec((nk, nj, ni), flat)?);
        }

        Ok(Self {
            time,
            cycle,
            variables,
            dimensions,
            fields,
        })
    }

    /// Look up a parsed field or coordinate array by column name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&RTensor> {
        self.fields.get(name)
    }
}

fn parse_meta_line(line: &str) -> Result<(f64, i64, String)> {
    let mut time = None;
    let mut cycle = None;
    let mut variables = None;

    for token in line.split_whitespace() {
        if let Some(v) = token.strip_prefix("time=") {
            time = Some(
                v.parse::<f64>()
                    .map_err(|_| RheoError::parse_msg(format!("invalid time '{v}' in .tab")))?,
            );
        } else if let Some(v) = token.strip_prefix("cycle=") {
            cycle = Some(
                v.parse::<i64>()
                    .map_err(|_| RheoError::parse_msg(format!("invalid cycle '{v}' in .tab")))?,
            );
        } else if let Some(v) = token.strip_prefix("variables=") {
            variables = Some(v.to_string());
        }
    }

    match (time, cycle, variables) {
        (Some(t), Some(c), Some(v)) => Ok((t, c, v)),
        _ => Err(RheoError::parse_msg(
            "expected 'time=... cycle=... variables=...' in .tab header",
        )),
    }
}

fn parse_tab_headings(raw: &[&str]) -> Result<(usize, Vec<String>)> {
    if raw.len() >= 6 && raw[0] == "i" && raw[2] == "j" && raw[4] == "k" {
        let mut out = vec![raw[1].to_string(), raw[3].to_string()];
        out.extend(raw[5..].iter().map(|s| (*s).to_string()));
        Ok((3, out))
    } else if raw.len() >= 4 && matches!((raw[0], raw[2]), ("i", "j" | "k") | ("j", "k")) {
        let mut out = vec![raw[1].to_string()];
        out.extend(raw[3..].iter().map(|s| (*s).to_string()));
        Ok((2, out))
    } else if raw.len() >= 2 && matches!(raw[0], "i" | "j" | "k") {
        Ok((1, raw[1..].iter().map(|s| (*s).to_string()).collect()))
    } else {
        Err(RheoError::parse_msg(
            "could not parse coordinate index columns in .tab header",
        ))
    }
}

fn update_bounds(bounds: &mut Option<(i64, i64)>, val: i64) {
    *bounds = Some(match *bounds {
        Some((lo, hi)) => (lo.min(val), hi.max(val)),
        None => (val, val),
    });
}

fn span(bounds: Option<(i64, i64)>) -> Result<usize> {
    let (lo, hi) = bounds.ok_or_else(|| RheoError::parse_msg("empty .tab table"))?;
    usize::try_from(hi - lo + 1)
        .map_err(|_| RheoError::parse_msg("invalid index range in .tab table"))
}

#[cfg(test)]
mod tests {
    use super::Tab;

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
}
