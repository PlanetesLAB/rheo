//! Reader for `Athena++` legacy binary `.vtk` (`RECTILINEAR_GRID`) files.

use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use planetes_ext::types::{RTensor, RVector};

use crate::error::Result;
use crate::error::RheoError;

/// Parsed `Athena++` legacy binary VTK snapshot.
///
/// Scalar fields and each component of vector fields are stored as [`RTensor`]s
/// with shape `(nz, ny, nx)`, matching the crate-wide `(k, j, i)` convention.
#[derive(Debug, Clone)]
pub struct Vtk {
    /// Simulation time extracted from the comment header, if present.
    pub time: Option<f64>,
    /// Cell face coordinates along $x_1$ (length `nx + 1`, or `1` if collapsed).
    pub x_edges: RVector,
    /// Cell face coordinates along $x_2$ (length `ny + 1`, or `1` if collapsed).
    pub y_edges: RVector,
    /// Cell face coordinates along $x_3$ (length `nz + 1`, or `1` if collapsed).
    pub z_edges: RVector,
    /// Cell-centered scalar fields by name, each of shape `(nz, ny, nx)`.
    pub scalars: BTreeMap<String, RTensor>,
    /// Cell-centered vector fields by name, unpacked as `[comp1, comp2, comp3]`.
    pub vectors: BTreeMap<String, [RTensor; 3]>,
}

impl Vtk {
    /// Load and parse a legacy binary `.vtk` file from disk.
    ///
    /// # Errors
    /// Returns [`RheoError::MissingFile`] if `path` does not exist,
    /// [`RheoError::Io`] on I/O failure, or [`RheoError::Parse`] on malformed binary layout.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = fs::read(path).map_err(|err| {
            if err.kind() == ErrorKind::NotFound {
                RheoError::MissingFile(path.to_path_buf())
            } else {
                RheoError::io(path, err)
            }
        })?;
        Self::parse(&bytes).map_err(|err| match err {
            RheoError::Parse { message, .. } => RheoError::parse(path, message),
            other => other,
        })
    }

    /// Parse raw bytes of an `Athena++` legacy binary `.vtk` file.
    ///
    /// # Errors
    /// Returns [`RheoError::Parse`] or [`RheoError::InvalidDimensions`] if the
    /// header, coordinate blocks, or cell data sections are truncated or malformed.
    pub fn parse(raw: &[u8]) -> Result<Self> {
        let mut cursor = 0usize;
        let mut time = None;

        // Skip leading '#' comment lines (VTK title/metadata header).
        while cursor < raw.len() && raw[cursor] == b'#' {
            let line = read_ascii_line(raw, &mut cursor)?;
            if time.is_none() {
                time = extract_time_from_comment(line);
            }
        }

        // Some writers include a non-'#' title line before BINARY; handle both forms.
        let mut next_line = read_ascii_line(raw, &mut cursor)?;
        if next_line.trim() != "BINARY" {
            if time.is_none() {
                time = extract_time_from_comment(next_line);
            }
            next_line = read_ascii_line(raw, &mut cursor)?;
        }
        if next_line.trim() != "BINARY" {
            return Err(RheoError::parse_msg(format!(
                "expected 'BINARY' in VTK header, found '{next_line}'"
            )));
        }

        let dataset_line = read_ascii_line(raw, &mut cursor)?;
        if dataset_line.trim() != "DATASET RECTILINEAR_GRID" {
            return Err(RheoError::UnsupportedFormat(format!(
                "expected 'DATASET RECTILINEAR_GRID', found '{dataset_line}'"
            )));
        }

        let dim_line = read_ascii_line(raw, &mut cursor)?;
        let face_dims = parse_dimensions_line(dim_line)?;

        let x_edges = read_coordinates(raw, &mut cursor, 'X', face_dims[0])?;
        let y_edges = read_coordinates(raw, &mut cursor, 'Y', face_dims[1])?;
        let z_edges = read_coordinates(raw, &mut cursor, 'Z', face_dims[2])?;

        let nx = face_dims[0].saturating_sub(1).max(1);
        let ny = face_dims[1].saturating_sub(1).max(1);
        let nz = face_dims[2].saturating_sub(1).max(1);
        let n_cells = nx * ny * nz;

        let cell_line = read_non_empty_ascii_line(raw, &mut cursor)?;
        let expected_cell_header = format!("CELL_DATA {n_cells}");
        if cell_line.trim() != expected_cell_header {
            return Err(RheoError::parse_msg(format!(
                "expected '{expected_cell_header}', found '{cell_line}'"
            )));
        }

        let mut scalars = BTreeMap::new();
        let mut vectors = BTreeMap::new();

        while let Some(header) = read_optional_non_empty_ascii_line(raw, &mut cursor)? {
            let trimmed = header.trim();
            if let Some(rest) = trimmed.strip_prefix("SCALARS ") {
                let name = rest
                    .split_whitespace()
                    .next()
                    .ok_or_else(|| RheoError::parse_msg("missing scalar name in VTK"))?
                    .to_string();
                let lookup = read_ascii_line(raw, &mut cursor)?;
                if !lookup.trim().starts_with("LOOKUP_TABLE") {
                    return Err(RheoError::parse_msg(format!(
                        "expected LOOKUP_TABLE for scalar '{name}', found '{lookup}'"
                    )));
                }
                let values = read_be_f32_vec(raw, &mut cursor, n_cells)?;
                consume_optional_newline(raw, &mut cursor);
                scalars.insert(name, RTensor::from_shape_vec((nz, ny, nx), values)?);
            } else if let Some(rest) = trimmed.strip_prefix("VECTORS ") {
                let name = rest
                    .split_whitespace()
                    .next()
                    .ok_or_else(|| RheoError::parse_msg("missing vector name in VTK"))?
                    .to_string();
                let interleaved = read_be_f32_vec(raw, &mut cursor, n_cells * 3)?;
                consume_optional_newline(raw, &mut cursor);
                let mut c0 = Vec::with_capacity(n_cells);
                let mut c1 = Vec::with_capacity(n_cells);
                let mut c2 = Vec::with_capacity(n_cells);
                for tri in interleaved.as_chunks::<3>().0 {
                    c0.push(tri[0]);
                    c1.push(tri[1]);
                    c2.push(tri[2]);
                }
                vectors.insert(
                    name,
                    [
                        RTensor::from_shape_vec((nz, ny, nx), c0)?,
                        RTensor::from_shape_vec((nz, ny, nx), c1)?,
                        RTensor::from_shape_vec((nz, ny, nx), c2)?,
                    ],
                );
            } else {
                return Err(RheoError::parse_msg(format!(
                    "unexpected VTK data block header '{trimmed}'"
                )));
            }
        }

        Ok(Self {
            time,
            x_edges,
            y_edges,
            z_edges,
            scalars,
            vectors,
        })
    }

    /// Active grid shape `(nx, ny, nz)`.
    #[must_use]
    pub fn shape(&self) -> (usize, usize, usize) {
        (
            self.x_edges.len().saturating_sub(1).max(1),
            self.y_edges.len().saturating_sub(1).max(1),
            self.z_edges.len().saturating_sub(1).max(1),
        )
    }
}

fn read_ascii_line<'a>(raw: &'a [u8], cursor: &mut usize) -> Result<&'a str> {
    if *cursor >= raw.len() {
        return Err(RheoError::parse_msg("unexpected end of VTK file"));
    }
    let start = *cursor;
    let rel_end = raw[start..]
        .iter()
        .position(|&b| b == b'\n')
        .ok_or_else(|| RheoError::parse_msg("unterminated ASCII line in VTK header"))?;
    let end = start + rel_end;
    *cursor = end + 1;
    std::str::from_utf8(&raw[start..end])
        .map_err(|_| RheoError::parse_msg("non-UTF8 bytes in VTK ASCII header"))
}

fn read_non_empty_ascii_line<'a>(raw: &'a [u8], cursor: &mut usize) -> Result<&'a str> {
    loop {
        let line = read_ascii_line(raw, cursor)?;
        if !line.trim().is_empty() {
            return Ok(line);
        }
    }
}

fn read_optional_non_empty_ascii_line<'a>(
    raw: &'a [u8],
    cursor: &mut usize,
) -> Result<Option<&'a str>> {
    while *cursor < raw.len() {
        let line = read_ascii_line(raw, cursor)?;
        if !line.trim().is_empty() {
            return Ok(Some(line));
        }
    }
    Ok(None)
}

fn consume_optional_newline(raw: &[u8], cursor: &mut usize) {
    if raw.get(*cursor) == Some(&b'\n') {
        *cursor += 1;
    }
}

fn extract_time_from_comment(line: &str) -> Option<f64> {
    for token in line.split_whitespace() {
        if let Some(val) = token.strip_prefix("time=") {
            return val.trim_end_matches([',', ';']).parse::<f64>().ok();
        }
    }
    None
}

fn parse_dimensions_line(line: &str) -> Result<[usize; 3]> {
    let rest = line.trim().strip_prefix("DIMENSIONS ").ok_or_else(|| {
        RheoError::parse_msg(format!("expected 'DIMENSIONS ...', found '{line}'"))
    })?;
    let nums: Vec<usize> = rest
        .split_whitespace()
        .map(|s| {
            s.parse::<usize>()
                .map_err(|_| RheoError::parse_msg(format!("invalid VTK dimension '{s}'")))
        })
        .collect::<Result<_>>()?;
    if nums.len() != 3 {
        return Err(RheoError::InvalidDimensions {
            context: "VTK DIMENSIONS".to_string(),
            expected: 3,
            actual: nums.len(),
        });
    }
    Ok([nums[0], nums[1], nums[2]])
}

fn read_coordinates(raw: &[u8], cursor: &mut usize, axis: char, n_faces: usize) -> Result<RVector> {
    let header = read_non_empty_ascii_line(raw, cursor)?;
    let expected = format!("{axis}_COORDINATES {n_faces} float");
    if header.trim() != expected {
        return Err(RheoError::parse_msg(format!(
            "expected '{expected}', found '{header}'"
        )));
    }
    let vals = read_be_f32_vec(raw, cursor, n_faces)?;
    consume_optional_newline(raw, cursor);
    Ok(RVector::from_vec(vals))
}

fn read_be_f32_vec(raw: &[u8], cursor: &mut usize, count: usize) -> Result<Vec<f64>> {
    let n_bytes = count * 4;
    if raw.len() - *cursor < n_bytes {
        return Err(RheoError::InvalidDimensions {
            context: "VTK binary block".to_string(),
            expected: n_bytes,
            actual: raw.len() - *cursor,
        });
    }
    let slice = &raw[*cursor..*cursor + n_bytes];
    *cursor += n_bytes;
    let mut out = Vec::with_capacity(count);
    for &bytes in slice.as_chunks::<4>().0 {
        out.push(f64::from(f32::from_be_bytes(bytes)));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::Vtk;

    #[test]
    fn parses_binary_rectilinear_vtk() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"# vtk DataFile Version 2.0\n");
        buf.extend_from_slice(b"# Athena++ data at time=2.500000e+00\n");
        buf.extend_from_slice(b"BINARY\n");
        buf.extend_from_slice(b"DATASET RECTILINEAR_GRID\n");
        buf.extend_from_slice(b"DIMENSIONS 3 2 2\n");

        buf.extend_from_slice(b"X_COORDINATES 3 float\n");
        for v in [0.0f32, 1.0, 2.0] {
            buf.extend_from_slice(&v.to_be_bytes());
        }
        buf.push(b'\n');

        buf.extend_from_slice(b"Y_COORDINATES 2 float\n");
        for v in [0.0f32, 1.0] {
            buf.extend_from_slice(&v.to_be_bytes());
        }
        buf.push(b'\n');

        buf.extend_from_slice(b"Z_COORDINATES 2 float\n");
        for v in [0.0f32, 1.0] {
            buf.extend_from_slice(&v.to_be_bytes());
        }
        buf.push(b'\n');

        buf.extend_from_slice(b"CELL_DATA 2\n");
        buf.extend_from_slice(b"SCALARS rho float\nLOOKUP_TABLE default\n");
        for v in [1.5f32, 2.5] {
            buf.extend_from_slice(&v.to_be_bytes());
        }
        buf.push(b'\n');

        buf.extend_from_slice(b"VECTORS vel float\n");
        for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
            buf.extend_from_slice(&v.to_be_bytes());
        }
        buf.push(b'\n');

        let vtk = Vtk::parse(&buf).unwrap();
        assert!((vtk.time.unwrap() - 2.5).abs() < 1e-12);
        assert_eq!(vtk.shape(), (2, 1, 1));
        assert!((vtk.scalars["rho"][[0, 0, 1]] - 2.5).abs() < 1e-6);
        assert!((vtk.vectors["vel"][2][[0, 0, 1]] - 6.0).abs() < 1e-6);
    }
}
