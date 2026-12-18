//! Parser for `FARGO3D` `variables.par` parameter files.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::error::Result;
use crate::error::RheoError;

/// Key--value runtime parameters parsed from a `FARGO3D` `variables.par` file.
///
/// Keys are normalized to uppercase to match `FARGO3D`'s case-insensitive
/// parameter lookup.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Parameters {
    entries: BTreeMap<String, String>,
}

impl Parameters {
    /// Load and parse a `variables.par` file from disk.
    ///
    /// # Errors
    /// Returns [`RheoError::MissingFile`] if `path` does not exist,
    /// [`RheoError::Io`] on I/O failure, or [`RheoError::Parse`] on malformed lines.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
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

    /// Parse `variables.par` text into a [`Parameters`] map.
    ///
    /// Blank lines and `#` comments are ignored.
    ///
    /// # Errors
    /// Returns [`RheoError::Parse`] if a non-empty line has a key without a value.
    pub fn parse(text: &str) -> Result<Self> {
        let mut entries = BTreeMap::new();
        for (line_no, raw_line) in text.lines().enumerate() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let Some((key, rest)) = line.split_once(char::is_whitespace) else {
                return Err(RheoError::parse_msg(format!(
                    "line {}: missing value for parameter '{line}'",
                    line_no + 1
                )));
            };
            let value = rest.trim();
            if value.is_empty() {
                return Err(RheoError::parse_msg(format!(
                    "line {}: missing value for parameter '{key}'",
                    line_no + 1
                )));
            }
            entries.insert(key.to_ascii_uppercase(), value.to_string());
        }
        Ok(Self { entries })
    }

    /// Look up a raw parameter value by case-insensitive key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&str> {
        self.entries
            .get(&key.to_ascii_uppercase())
            .map(String::as_str)
    }

    /// Return a required string parameter.
    ///
    /// # Errors
    /// Returns [`RheoError::Parse`] if `key` is absent.
    pub fn require_str(&self, key: &str) -> Result<&str> {
        self.get(key)
            .ok_or_else(|| RheoError::parse_msg(format!("missing required parameter '{key}'")))
    }

    /// Parse an optional `f64` parameter.
    ///
    /// # Errors
    /// Returns [`RheoError::Parse`] if the parameter exists but cannot be parsed as `f64`.
    pub fn get_f64(&self, key: &str) -> Result<Option<f64>> {
        let Some(raw) = self.get(key) else {
            return Ok(None);
        };
        raw.parse::<f64>().map(Some).map_err(|_| {
            RheoError::parse_msg(format!("parameter '{key}' has invalid float value '{raw}'"))
        })
    }

    /// Parse a required `f64` parameter.
    ///
    /// # Errors
    /// Returns [`RheoError::Parse`] if `key` is absent or not a valid `f64`.
    pub fn require_f64(&self, key: &str) -> Result<f64> {
        self.get_f64(key)?
            .ok_or_else(|| RheoError::parse_msg(format!("missing required parameter '{key}'")))
    }

    /// Parse an optional `usize` parameter.
    ///
    /// # Errors
    /// Returns [`RheoError::Parse`] if the parameter exists but cannot be parsed as `usize`.
    pub fn get_usize(&self, key: &str) -> Result<Option<usize>> {
        let Some(raw) = self.get(key) else {
            return Ok(None);
        };
        raw.parse::<usize>().map(Some).map_err(|_| {
            RheoError::parse_msg(format!(
                "parameter '{key}' has invalid integer value '{raw}'"
            ))
        })
    }

    /// Parse a required `usize` parameter.
    ///
    /// # Errors
    /// Returns [`RheoError::Parse`] if `key` is absent or not a valid `usize`.
    pub fn require_usize(&self, key: &str) -> Result<usize> {
        self.get_usize(key)?
            .ok_or_else(|| RheoError::parse_msg(format!("missing required parameter '{key}'")))
    }

    /// Parse an optional boolean parameter (`0`/`1`, `yes`/`no`, `true`/`false`).
    ///
    /// # Errors
    /// Returns [`RheoError::Parse`] if the parameter exists with an unrecognized boolean value.
    pub fn get_bool(&self, key: &str) -> Result<Option<bool>> {
        let Some(raw) = self.get(key) else {
            return Ok(None);
        };
        match raw.to_ascii_lowercase().as_str() {
            "1" | "yes" | "true" | "y" => Ok(Some(true)),
            "0" | "no" | "false" | "n" => Ok(Some(false)),
            _ => Err(RheoError::parse_msg(format!(
                "parameter '{key}' has invalid boolean value '{raw}'"
            ))),
        }
    }

    /// Iterate over all `(key, value)` pairs in sorted uppercase key order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    /// Number of stored parameters.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no parameters are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::Parameters;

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
}
