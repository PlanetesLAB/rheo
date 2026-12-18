//! Parser for `FARGO3D` `summary<N>.dat` snapshot metadata files.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::error::Result;
use crate::error::RheoError;

/// Metadata extracted from a `FARGO3D` `summary<N>.dat` file.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Summary {
    /// Output index recorded in `OUTPUT SPECIFIC SECTION`.
    pub output_index: Option<usize>,
    /// Simulation time recorded in `OUTPUT SPECIFIC SECTION` (in simulation units).
    pub time: Option<f64>,
    /// Compile-time preprocessor flags from `COMPILATION OPTION SECTION` (e.g., `"-DCGS"`).
    pub compile_flags: Vec<String>,
    /// Ghost layer counts `[nghx, nghy, nghz]` from `COMPILATION OPTION SECTION`.
    pub ghosts: Option<[usize; 3]>,
    /// Evaluated numeric values from `PREPROCESSOR MACROS SECTION` (e.g., `R0`, `MSTAR`, `G`).
    pub macros: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section {
    Other,
    Compilation,
    OutputSpecific,
    Macros,
}

impl Summary {
    /// Load and parse a `summary<N>.dat` file from disk.
    ///
    /// # Errors
    /// Returns [`RheoError::MissingFile`] if `path` does not exist or
    /// [`RheoError::Io`] on I/O failure.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                RheoError::MissingFile(path.to_path_buf())
            } else {
                RheoError::io(path, err)
            }
        })?;
        Ok(Self::parse(&text))
    }

    /// Parse the text of a `summary<N>.dat` file.
    #[must_use]
    pub fn parse(text: &str) -> Self {
        let mut summary = Self::default();
        let mut section = Section::Other;

        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.chars().all(|c| c == '=') {
                continue;
            }
            if line.ends_with("SECTION:") || line == "SUMMARY:" {
                section = match line {
                    "COMPILATION OPTION SECTION:" => Section::Compilation,
                    "OUTPUT SPECIFIC SECTION:" => Section::OutputSpecific,
                    "PREPROCESSOR MACROS SECTION:" => Section::Macros,
                    _ => Section::Other,
                };
                continue;
            }

            match section {
                Section::Compilation => parse_compilation_line(line, &mut summary),
                Section::OutputSpecific => parse_output_line(line, &mut summary),
                Section::Macros => parse_macro_line(line, &mut summary),
                Section::Other => {}
            }
        }

        summary
    }

    /// Returns `true` if a compile-time `-D<flag>` or `-D<flag>=...` flag is present.
    #[must_use]
    pub fn has_flag(&self, flag: &str) -> bool {
        self.compile_flags.iter().any(|token| {
            let Some(body) = token.strip_prefix("-D") else {
                return false;
            };
            body == flag || body.strip_prefix(flag).is_some_and(|r| r.starts_with('='))
        })
    }

    /// Returns the assigned value for a `-D<flag>=<value>` compile option, if present.
    #[must_use]
    pub fn flag_value(&self, flag: &str) -> Option<&str> {
        self.compile_flags.iter().find_map(|token| {
            let body = token.strip_prefix("-D")?;
            let rest = body.strip_prefix(flag)?;
            rest.strip_prefix('=')
        })
    }

    /// Returns `true` if the simulation was compiled with `-DCGS`.
    #[must_use]
    pub fn is_cgs(&self) -> bool {
        self.has_flag("CGS")
    }

    /// Returns `true` if the simulation was compiled with `-DISOTHERMAL`.
    #[must_use]
    pub fn is_isothermal(&self) -> bool {
        self.has_flag("ISOTHERMAL")
    }

    /// Returns `true` if the simulation was compiled with `-DFLOAT` (32-bit floats).
    #[must_use]
    pub fn is_float32(&self) -> bool {
        self.has_flag("FLOAT")
    }

    /// Look up an evaluated preprocessor macro value by name (e.g., `"R0"`, `"MSTAR"`, `"G"`).
    #[must_use]
    pub fn macro_value(&self, name: &str) -> Option<f64> {
        self.macros.get(name).copied()
    }
}

fn parse_compilation_line(line: &str, summary: &mut Summary) {
    if let Some(rest) = line.strip_prefix("Ghost layer sizes:") {
        let mut ghost_x = None;
        let mut ghost_y = None;
        let mut ghost_z = None;
        for token in rest.split_whitespace() {
            if let Some((k, v)) = token.split_once('=')
                && let Ok(n) = v.parse::<usize>()
            {
                match k {
                    "NGHX" => ghost_x = Some(n),
                    "NGHY" => ghost_y = Some(n),
                    "NGHZ" => ghost_z = Some(n),
                    _ => {}
                }
            }
        }
        if let (Some(x), Some(y), Some(z)) = (ghost_x, ghost_y, ghost_z) {
            summary.ghosts = Some([x, y, z]);
        }
    } else if line.starts_with("-D") {
        summary
            .compile_flags
            .extend(line.split_whitespace().map(str::to_string));
    }
}

fn parse_output_line(line: &str, summary: &mut Summary) {
    // Format: "OUTPUT 80 at simulation time 2.704e+13 (2026-12-11 14:34:09)"
    let Some(rest) = line.strip_prefix("OUTPUT ") else {
        return;
    };
    let mut parts = rest.split_whitespace();
    if let Some(idx_str) = parts.next()
        && let Ok(idx) = idx_str.parse::<usize>()
    {
        summary.output_index = Some(idx);
    }
    if let Some((_, after_time)) = rest.split_once("simulation time")
        && let Some(time_str) = after_time.split_whitespace().next()
        && let Ok(time) = time_str.parse::<f64>()
    {
        summary.time = Some(time);
    }
}

fn parse_macro_line(line: &str, summary: &mut Summary) {
    // Format: "R0 = ((5.2*1.49597871e13)) = 7.77909e+13"
    let Some((name, _)) = line.split_once('=') else {
        return;
    };
    let Some((_, val_str)) = line.rsplit_once('=') else {
        return;
    };
    let name = name.trim();
    if !name.is_empty()
        && let Ok(val) = val_str.trim().parse::<f64>()
    {
        summary.macros.insert(name.to_string(), val);
    }
}

#[cfg(test)]
mod tests {
    use super::Summary;

    #[test]
    fn parses_maitrey_box_summary_excerpt() {
        let text = "\
==============================
COMPILATION OPTION SECTION:
==============================
-DBIGMEM -DCGS -DPARALLEL -DGPU -DNFLUIDS=1 -DX -DY -DZ -DCARTESIAN -DISOTHERMAL
Ghost layer sizes: NGHX=0\tNGHY=3\tNGHZ=3

==============================
OUTPUT SPECIFIC SECTION:
==============================
OUTPUT 80 at simulation time 2.704e+13 (2026-12-11 14:34:09)

==============================
PREPROCESSOR MACROS SECTION:
==============================
R0 = ((5.2*1.49597871e13)) = 7.77909e+13
G = (6.674e-8) = 6.674e-08
";
        let s = Summary::parse(text);
        assert_eq!(s.output_index, Some(80));
        assert!((s.time.unwrap() - 2.704e13).abs() < 1e7);
        assert!(s.is_cgs());
        assert!(s.is_isothermal());
        assert!(!s.is_float32());
        assert_eq!(s.flag_value("NFLUIDS"), Some("1"));
        assert_eq!(s.ghosts, Some([0, 3, 3]));
        assert!((s.macro_value("G").unwrap() - 6.674e-8).abs() < 1e-14);
    }
}
