use std::collections::HashMap;
use std::fs;
use std::vec::Vec;

const FILE_NAME: &str = "input.txt";

fn main() {
    let input = fs::read_to_string(FILE_NAME).expect("failed to read file");
    let mut map: std::collections::HashMap<u16, u16> = HashMap::new();
    for line in input.lines() {
        let number: u16 = line.parse().expect("invalid integer");
        let count = map.entry(number).or_insert(0);
        *count += 1;
    }

    let mut tuple_list: std::vec::Vec<(u16, u16)> = Vec::new();

    for key in map.keys() {
        let count = map.get(key).expect("need value for key");
        let key_count_tuple = (*key, *count);
        tuple_list.push(key_count_tuple);
    }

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

    println!(
        "The part one final answer is that {} * {} * {} equals {}",
        first_value, second_value, third_value, product
    );

    println!(
        "The part two final answer is that {} * {} * {} equals {}",
        first_last, second_last, third_last, smallest_three_product
    );
}
