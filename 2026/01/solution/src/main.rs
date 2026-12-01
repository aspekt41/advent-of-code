use std::collections::HashMap;
use std::fs;
use std::hint::black_box;
use std::time::Instant;
use std::vec::Vec;

const FILE_NAME: &str = "input.txt";
const RUNS: u32 = 10_000;

// (first, second, third, product)
type Answer = (u128, u128, u128, u128);

fn solve(input: &str) -> (Answer, Answer) {
    let mut map: std::collections::HashMap<u16, u16> = HashMap::new();
    for line in input.lines() {
        let number: u16 = line.parse().expect("invalid integer");
        let count = map.entry(number).or_insert(0);
        *count += 1;
    }

    let mut tuple_list: Vec<(u16, u16)> = map.into_iter().collect();

    tuple_list.sort_by_key(|&(_, c)| c);
    let first_last: u128 = tuple_list[0].0.into();
    let second_last: u128 = tuple_list[1].0.into();
    let third_last: u128 = tuple_list[2].0.into();
    let smallest_three_product = first_last * second_last * third_last;

    tuple_list.reverse();

    let first_value: u128 = tuple_list[0].0.into();
    let second_value: u128 = tuple_list[1].0.into();
    let third_value: u128 = tuple_list[2].0.into();

    let product: u128 = first_value * second_value * third_value;

    (
        (first_value, second_value, third_value, product),
        (first_last, second_last, third_last, smallest_three_product),
    )
}

fn main() {
    let input = fs::read_to_string(FILE_NAME).expect("failed to read file");

    let (
        (first_value, second_value, third_value, product),
        (first_last, second_last, third_last, smallest_three_product),
    ) = solve(&input);

    println!(
        "The part one final answer is that {} * {} * {} equals {}",
        first_value, second_value, third_value, product
    );

    println!(
        "The part two final answer is that {} * {} * {} equals {}",
        first_last, second_last, third_last, smallest_three_product
    );

    // Timing: file is read once above; only solve() is measured.
    // black_box keeps the optimizer from skipping or hoisting the work.
    let start = Instant::now();
    for _ in 0..RUNS {
        black_box(solve(black_box(&input)));
    }
    let elapsed = start.elapsed();
    println!(
        "{} runs in {:?}, avg {:?} per run",
        RUNS,
        elapsed,
        elapsed / RUNS
    );
}
