//! Sequential unformatted Fortran binary record reader.

use std::io::SeekFrom;
use std::io::{Read, Seek};
use std::path::{Path, PathBuf};

use crate::error::Result;
use crate::error::RheoError;

/// Byte order of Fortran unformatted record markers and payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Endian {
    Little,
    Big,
}

/// Reader for Fortran sequential unformatted binary files (`[u32 len][payload][u32 len]`).
pub(crate) struct FortranReader<R> {
    reader: R,
    path: PathBuf,
    endian: Endian,
}

impl<R: Read + Seek> FortranReader<R> {
    /// Wrap a seekable stream, detecting byte order by expecting the first record
    /// to be a 4-byte integer (`ncpu`).
    pub(crate) fn new(mut reader: R, path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut marker = [0u8; 4];
        reader
            .read_exact(&mut marker)
            .map_err(|err| RheoError::io(&path, err))?;
        reader
            .seek(SeekFrom::Start(0))
            .map_err(|err| RheoError::io(&path, err))?;

        let endian = if u32::from_le_bytes(marker) == 4 {
            Endian::Little
        } else if u32::from_be_bytes(marker) == 4 {
            Endian::Big
        } else {
            return Err(RheoError::parse(
                &path,
                format!(
                    "unexpected initial Fortran record marker {marker:02x?} (expected 4-byte integer record)"
                ),
            ));
        };

        Ok(Self {
            reader,
            path,
            endian,
        })
    }

    fn read_marker(&mut self) -> Result<usize> {
        let mut buf = [0u8; 4];
        self.reader
            .read_exact(&mut buf)
            .map_err(|err| RheoError::io(&self.path, err))?;
        let val = match self.endian {
            Endian::Little => u32::from_le_bytes(buf),
            Endian::Big => u32::from_be_bytes(buf),
        };
        Ok(val as usize)
    }

    fn verify_trailer(&mut self, expected: usize) -> Result<()> {
        let trailer = self.read_marker()?;
        if trailer != expected {
            return Err(RheoError::InvalidDimensions {
                context: format!("Fortran record trailer in {}", self.path.display()),
                expected,
                actual: trailer,
            });
        }
        Ok(())
    }

    /// Read the raw payload bytes of the next Fortran record.
    pub(crate) fn read_record_bytes(&mut self) -> Result<Vec<u8>> {
        let len = self.read_marker()?;
        let mut buf = vec![0u8; len];
        self.reader
            .read_exact(&mut buf)
            .map_err(|err| RheoError::io(&self.path, err))?;
        self.verify_trailer(len)?;
        Ok(buf)
    }

    /// Skip the next Fortran record without allocating its payload.
    pub(crate) fn skip_record(&mut self) -> Result<()> {
        let len = self.read_marker()?;
        let offset = i64::try_from(len)
            .map_err(|_| RheoError::parse(&self.path, "Fortran record length exceeds i64"))?;
        self.reader
            .seek(SeekFrom::Current(offset))
            .map_err(|err| RheoError::io(&self.path, err))?;
        self.verify_trailer(len)
    }

    /// Read a record containing a single 32-bit signed integer.
    pub(crate) fn read_i32(&mut self) -> Result<i32> {
        let bytes = self.read_record_bytes()?;
        if bytes.len() != 4 {
            return Err(RheoError::InvalidDimensions {
                context: format!("i32 record in {}", self.path.display()),
                expected: 4,
                actual: bytes.len(),
            });
        }
        let arr: [u8; 4] = bytes.try_into().expect("4 bytes");
        Ok(self.decode_i32(arr))
    }

    /// Read a record containing an array of 32-bit signed integers.
    pub(crate) fn read_i32_vec(&mut self) -> Result<Vec<i32>> {
        let bytes = self.read_record_bytes()?;
        if !bytes.len().is_multiple_of(4) {
            return Err(RheoError::InvalidDimensions {
                context: format!("i32 vector record in {}", self.path.display()),
                expected: (bytes.len() / 4) * 4,
                actual: bytes.len(),
            });
        }
        let mut out = Vec::with_capacity(bytes.len() / 4);
        for &chunk in bytes.as_chunks::<4>().0 {
            out.push(self.decode_i32(chunk));
        }
        Ok(out)
    }

    /// Read a record containing a single 64-bit float.
    pub(crate) fn read_f64(&mut self) -> Result<f64> {
        let bytes = self.read_record_bytes()?;
        if bytes.len() != 8 {
            return Err(RheoError::InvalidDimensions {
                context: format!("f64 record in {}", self.path.display()),
                expected: 8,
                actual: bytes.len(),
            });
        }
        let arr: [u8; 8] = bytes.try_into().expect("8 bytes");
        Ok(self.decode_f64(arr))
    }

    /// Read a record containing an array of 64-bit floats (or 32-bit floats if
    /// `bytes.len() == expected_count * 4`).
    pub(crate) fn read_real_vec(&mut self, expected_count: usize) -> Result<Vec<f64>> {
        let bytes = self.read_record_bytes()?;
        if bytes.len() == expected_count * 8 {
            let mut out = Vec::with_capacity(expected_count);
            for &chunk in bytes.as_chunks::<8>().0 {
                out.push(self.decode_f64(chunk));
            }
            Ok(out)
        } else if bytes.len() == expected_count * 4 {
            let mut out = Vec::with_capacity(expected_count);
            for &chunk in bytes.as_chunks::<4>().0 {
                out.push(f64::from(self.decode_f32(chunk)));
            }
            Ok(out)
        } else {
            Err(RheoError::InvalidDimensions {
                context: format!("float vector record in {}", self.path.display()),
                expected: expected_count * 8,
                actual: bytes.len(),
            })
        }
    }

    /// Read a character record as a trimmed UTF-8/ASCII string.
    pub(crate) fn read_string(&mut self) -> Result<String> {
        let bytes = self.read_record_bytes()?;
        let text = String::from_utf8_lossy(&bytes);
        Ok(text.trim_matches([' ', '\0']).to_string())
    }

    fn decode_i32(&self, bytes: [u8; 4]) -> i32 {
        match self.endian {
            Endian::Little => i32::from_le_bytes(bytes),
            Endian::Big => i32::from_be_bytes(bytes),
        }
    }

    fn decode_f32(&self, bytes: [u8; 4]) -> f32 {
        match self.endian {
            Endian::Little => f32::from_le_bytes(bytes),
            Endian::Big => f32::from_be_bytes(bytes),
        }
    }

    fn decode_f64(&self, bytes: [u8; 8]) -> f64 {
        match self.endian {
            Endian::Little => f64::from_le_bytes(bytes),
            Endian::Big => f64::from_be_bytes(bytes),
        }
    }
}
