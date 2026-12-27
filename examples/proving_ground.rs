use ternary_tensor::*;
fn main() {
    let a = TernaryTensor::matrix(2, 2, vec![Trit::Pos, Trit::Neg, Trit::Zero, Trit::Pos]);
    let b = TernaryTensor::matrix(2, 2, vec![Trit::Pos, Trit::Zero, Trit::Neg, Trit::Pos]);
    let c = matmul(&a, &b);
    let vals: Vec<i64> = (0..2)
        .flat_map(|i| (0..2).map(move |j| (i, j)))
        .map(|(i, j)| match c.get(&[i, j]) {
            Trit::Pos => 1,
            Trit::Neg => -1,
            Trit::Zero => 0,
        })
        .collect();
    let checksum: i64 = vals
        .iter()
        .enumerate()
        .map(|(k, v)| v * (k as i64 + 1) * (k as i64 + 1) * 1000)
        .sum();
    println!(
        "PROVING ternary-tensor vals={:?} checksum={}",
        vals, checksum
    );
    assert_eq!(c.get(&[0, 0]), Trit::Pos);
}
