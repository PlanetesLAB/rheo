use athers::utils::parse_float;

fn main() {
    println!("{:?}", parse_float("3.14"));
    println!("{:?}", parse_float("-1.2e3"));
    println!("{:?}", parse_float("  +0.001"));
    println!("{:?}", parse_float("inf"));
}
