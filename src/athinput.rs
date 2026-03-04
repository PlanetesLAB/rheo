use std::io::{BufRead, BufReader};

use num_complex::Complex64;

use crate::error::Result;

pub enum AthinputValue {
    Int(i64),
    Float(f64),
    Complex(Complex64),
    Text(String),
}

pub struct Athinput {
    pub time: f64,
    pub dimensions: Vec<usize>,
    pub values: Vec<AthinputValue>,
}

/// Read and parse an input file used by Athena++.
pub fn athinput<P>(path: P) -> Result<()>
where
    P: AsRef<std::path::Path>,
{
    let file = std::fs::File::open(path)?;
    let reader = BufReader::new(file);

    let lines: Vec<String> = reader
        .lines()
        .filter_map(|line| {
            let line = line.ok()?;
            let cleaned = line.split("#").next()?.trim().to_string();
            if cleaned.is_empty() {
                None
            } else {
                Some(cleaned)
            }
        })
        .collect();

    Ok(())
}
