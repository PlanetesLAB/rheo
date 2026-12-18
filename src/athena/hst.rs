//! Reader for `Athena++` `.hst` history time-series files.

use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use planetes_ext::types::RVector;

use crate::error::Result;
use crate::error::RheoError;

/// History time-series columns parsed from an `Athena++` `.hst` file.
#[derive(Debug, Clone)]
pub struct Hst {
    column_names: Vec<String>,
    columns: BTreeMap<String, RVector>,
}

impl Hst {
    /// Load a `.hst` file, keeping the most recent header block and pruning
    /// overlapping time branches left by restarts.
    ///
    /// # Errors
    /// Returns an error if the file cannot be read, lacks a valid header, or
    /// contains malformed numeric rows.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::load(path, true)
    }

    /// Load a `.hst` file without pruning overlapping restart time branches.
    ///
    /// # Errors
    /// Returns an error if the file cannot be read, lacks a valid header, or
    /// contains malformed numeric rows.
    pub fn from_file_raw(path: impl AsRef<Path>) -> Result<Self> {
        Self::load(path, false)
    }

    fn load(path: impl AsRef<Path>, prune_restarts: bool) -> Result<Self> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|err| {
            if err.kind() == ErrorKind::NotFound {
                RheoError::MissingFile(path.to_path_buf())
            } else {
                RheoError::io(path, err)
            }
        })?;
        Self::parse(&text, prune_restarts).map_err(|err| match err {
            RheoError::Parse { message, .. } => RheoError::parse(path, message),
            other => other,
        })
    }

    /// Parse `.hst` text into named time-series columns.
    ///
    /// # Errors
    /// Returns [`RheoError::Parse`] if the header is missing or malformed, if
    /// restart pruning is requested without a leading `time` column, or if a
    /// numeric value cannot be parsed.
    pub fn parse(text: &str, prune_restarts: bool) -> Result<Self> {
        let lines: Vec<&str> = text.lines().collect();
        let header_idx = lines
            .iter()
            .rposition(|line| line.trim() == "# Athena++ history data")
            .ok_or_else(|| RheoError::parse_msg("missing '# Athena++ history data' header"))?;

        let col_line = lines
            .get(header_idx + 1)
            .ok_or_else(|| RheoError::parse_msg("missing column header line in .hst file"))?;
        let column_names = parse_hst_columns(col_line);
        if column_names.is_empty() {
            return Err(RheoError::parse_msg(
                "could not parse any '[i]=name' columns from .hst header",
            ));
        }

        let mut rows: Vec<Vec<f64>> = Vec::new();
        for (offset, raw_line) in lines[header_idx + 2..].iter().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut row = Vec::with_capacity(column_names.len());
            for tok in line.split_whitespace().take(column_names.len()) {
                let val = tok.parse::<f64>().map_err(|_| {
                    RheoError::parse_msg(format!(
                        "line {}: invalid float '{tok}'",
                        header_idx + 3 + offset
                    ))
                })?;
                row.push(val);
            }
            if row.len() != column_names.len() {
                return Err(RheoError::InvalidDimensions {
                    context: format!("line {} of .hst", header_idx + 3 + offset),
                    expected: column_names.len(),
                    actual: row.len(),
                });
            }
            rows.push(row);
        }

        if prune_restarts {
            if column_names[0] != "time" {
                return Err(RheoError::parse_msg(
                    "cannot prune restart branches without a leading 'time' column",
                ));
            }
            prune_restart_branches(&mut rows);
        }

        let n_rows = rows.len();
        let mut columns = BTreeMap::new();
        for (col_idx, name) in column_names.iter().enumerate() {
            let mut vec = Vec::with_capacity(n_rows);
            for row in &rows {
                vec.push(row[col_idx]);
            }
            columns.insert(name.clone(), RVector::from_vec(vec));
        }

        Ok(Self {
            column_names,
            columns,
        })
    }

    /// Column names in file order.
    #[must_use]
    pub fn column_names(&self) -> &[String] {
        &self.column_names
    }

    /// Retrieve a column by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&RVector> {
        self.columns.get(name)
    }

    /// Convenience accessor for the `"time"` column.
    #[must_use]
    pub fn time(&self) -> Option<&RVector> {
        self.get("time")
    }

    /// Number of time-series samples.
    #[must_use]
    pub fn len(&self) -> usize {
        self.column_names
            .first()
            .and_then(|name| self.columns.get(name))
            .map_or(0, RVector::len)
    }

    /// Returns `true` if the history table has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn parse_hst_columns(line: &str) -> Vec<String> {
    let mut names = Vec::new();
    for token in line.split_whitespace() {
        if let Some(rest) = token.strip_prefix('[')
            && let Some((idx_part, name)) = rest.split_once("]=")
            && !idx_part.is_empty()
            && idx_part.chars().all(|c| c.is_ascii_digit())
            && !name.is_empty()
        {
            names.push(name.to_string());
        }
    }
    names
}

fn prune_restart_branches(rows: &mut Vec<Vec<f64>>) {
    let mut pruned: Vec<Vec<f64>> = Vec::with_capacity(rows.len());
    for row in rows.drain(..) {
        let t = row[0];
        while let Some(last) = pruned.last() {
            if last[0] >= t {
                pruned.pop();
            } else {
                break;
            }
        }
        pruned.push(row);
    }
    *rows = pruned;
}

#[cfg(test)]
mod tests {
    use super::Hst;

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
}
