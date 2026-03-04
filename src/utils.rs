pub fn parse_float(s: &str) -> Option<f64> {
    let mut s = s.trim_start();

    // sign
    let mut sign = 1.0;
    if let Some(rest) = s.strip_prefix('+') {
        s = rest;
    } else if let Some(rest) = s.strip_prefix('-') {
        sign = -1.0;
        s = rest;
    }

    // special values
    let lower = s.to_ascii_lowercase();
    if lower.starts_with("inf") {
        return Some(sign * f64::INFINITY);
    }
    if lower.starts_with("nan") {
        return Some(f64::NAN);
    }

    let mut int_part: u64 = 0;
    let mut frac_part: f64 = 0.0;
    let mut frac_div = 1.0;

    let mut chars = s.chars().peekable();

    // integer part
    while let Some(c) = chars.peek() {
        if c.is_ascii_digit() {
            int_part = int_part * 10 + (*c as u8 - b'0') as u64;
            chars.next();
        } else {
            break;
        }
    }

    // fraction
    if chars.peek() == Some(&'.') {
        chars.next();

        while let Some(c) = chars.peek() {
            if c.is_ascii_digit() {
                frac_part = frac_part * 10.0 + (*c as u8 - b'0') as f64;
                frac_div *= 10.0;
                chars.next();
            } else {
                break;
            }
        }
    }

    let mut value = int_part as f64 + frac_part / frac_div;

    // exponent
    if let Some(&c) = chars.peek()
        && (c == 'e' || c == 'E')
    {
        chars.next();

        let mut exp_sign = 1;
        if let Some(&c) = chars.peek() {
            if c == '+' {
                chars.next();
            } else if c == '-' {
                exp_sign = -1;
                chars.next();
            }
        }

        let mut exp = 0i32;
        while let Some(c) = chars.peek() {
            if c.is_ascii_digit() {
                exp = exp * 10 + (*c as u8 - b'0') as i32;
                chars.next();
            } else {
                break;
            }
        }

        value *= 10f64.powi(exp_sign * exp);
    }

    Some(sign * value)
}
