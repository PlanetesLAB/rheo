//! Parser for `Athena++` `athinput.*` parameter files.

use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use crate::error::Result;
use crate::error::RheoError;

/// Typed parameter value inside an `Athena++` input block.
#[derive(Debug, Clone, PartialEq)]
pub enum AthinputValue {
    /// Signed integer literal.
    Int(i64),
    /// Floating-point literal.
    Float(f64),
    /// Unparsed string value.
    Text(String),
}

impl AthinputValue {
    /// Return the value as `f64`, widening integers when needed.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            #[allow(clippy::cast_precision_loss)]
            Self::Int(v) => Some(*v as f64),
            Self::Float(v) => Some(*v),
            Self::Text(_) => None,
        }
    }

    /// Return the value as `i64` if it is an integer.
    #[must_use]
    pub const fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            Self::Float(_) | Self::Text(_) => None,
        }
    }

    /// Return the value as `usize` if it is a nonnegative integer.
    #[must_use]
    pub fn as_usize(&self) -> Option<usize> {
        self.as_i64().and_then(|v| usize::try_from(v).ok())
    }

    /// Return the string slice if this value is text.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Text(s) => Some(s.as_str()),
            Self::Int(_) | Self::Float(_) => None,
        }
    }
}

/// Parsed `Athena++` input file grouped by `<block>` section name.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Athinput {
    blocks: BTreeMap<String, BTreeMap<String, AthinputValue>>,
}

impl Athinput {
    /// Load and parse an `athinput.*` file from disk.
    ///
    /// # Errors
    /// Returns [`RheoError::MissingFile`] if `path` does not exist,
    /// [`RheoError::Io`] on I/O failure, or [`RheoError::Parse`] on malformed syntax.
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

    /// Parse `Athena++` input text.
    ///
    /// Comments starting with `#` and blank lines are stripped. Each `<block>`
    /// header starts a new section of `key = value` assignments.
    ///
    /// # Errors
    /// Returns [`RheoError::Parse`] if a key--value line appears before any block
    /// header or lacks an `=` separator.
    pub fn parse(text: &str) -> Result<Self> {
        let mut blocks: BTreeMap<String, BTreeMap<String, AthinputValue>> = BTreeMap::new();
        let mut current_block: Option<String> = None;

        for (line_no, raw_line) in text.lines().enumerate() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix('<') {
                let Some(name) = rest.strip_suffix('>') else {
                    return Err(RheoError::parse_msg(format!(
                        "line {}: unclosed block header '{line}'",
                        line_no + 1
                    )));
                };
                let name = name.trim().to_string();
                blocks.entry(name.clone()).or_default();
                current_block = Some(name);
                continue;
            }

            let Some(block_name) = current_block.as_ref() else {
                return Err(RheoError::parse_msg(format!(
                    "line {}: assignment outside of any <block> header",
                    line_no + 1
                )));
            };
            let Some((key, val)) = line.split_once('=') else {
                return Err(RheoError::parse_msg(format!(
                    "line {}: expected 'key = value', found '{line}'",
                    line_no + 1
                )));
            };
            let key = key.trim().to_string();
            let parsed = parse_value(val.trim());
            blocks
                .entry(block_name.clone())
                .or_default()
                .insert(key, parsed);
        }

        Ok(Self { blocks })
    }

    /// Access all key--value pairs inside `<block>`.
    #[must_use]
    pub fn block(&self, name: &str) -> Option<&BTreeMap<String, AthinputValue>> {
        self.blocks.get(name)
    }

    /// Look up a typed value by `<block>` and `key`.
    #[must_use]
    pub fn get(&self, block: &str, key: &str) -> Option<&AthinputValue> {
        self.blocks.get(block)?.get(key)
    }

    /// Look up a floating-point value (widening integers automatically).
    #[must_use]
    pub fn get_f64(&self, block: &str, key: &str) -> Option<f64> {
        self.get(block, key)?.as_f64()
    }

    /// Look up an integer value as `i64`.
    #[must_use]
    pub fn get_i64(&self, block: &str, key: &str) -> Option<i64> {
        self.get(block, key)?.as_i64()
    }

    /// Look up a nonnegative integer value as `usize`.
    #[must_use]
    pub fn get_usize(&self, block: &str, key: &str) -> Option<usize> {
        self.get(block, key)?.as_usize()
    }

    /// Look up a text value.
    #[must_use]
    pub fn get_str(&self, block: &str, key: &str) -> Option<&str> {
        self.get(block, key)?.as_str()
    }

    /// Iterate over all block names in sorted order.
    pub fn block_names(&self) -> impl Iterator<Item = &str> {
        self.blocks.keys().map(String::as_str)
    }
}

fn parse_value(raw: &str) -> AthinputValue {
    // Preserve identifiers containing underscores as text.
    if raw.contains('_') {
        return AthinputValue::Text(raw.to_string());
    }
    if let Ok(v) = raw.parse::<i64>() {
        return AthinputValue::Int(v);
    }
    if let Ok(v) = raw.parse::<f64>() {
        return AthinputValue::Float(v);
    }
    AthinputValue::Text(raw.to_string())
}

#[cfg(test)]
mod tests {
    use super::Athinput;
    use super::AthinputValue;

    #[test]
    fn parses_blocks_comments_and_types() {
        let text = "\
<comment>
problem = disk infall

<mesh>
nx1 = 64 # radial zones
x1min = 0.5
x1max = 5.0
x1rat = 1.02
ix1_bc = outflow

<time>
tlim = 100.0
";
        let inp = Athinput::parse(text).unwrap();
        assert_eq!(inp.get_str("comment", "problem"), Some("disk infall"));
        assert_eq!(inp.get_usize("mesh", "nx1"), Some(64));
        assert!((inp.get_f64("mesh", "x1min").unwrap() - 0.5).abs() < 1e-15);
        assert_eq!(
            inp.get("mesh", "ix1_bc"),
            Some(&AthinputValue::Text("outflow".to_string()))
        );
        assert!((inp.get_f64("time", "tlim").unwrap() - 100.0).abs() < 1e-15);
    }
}
