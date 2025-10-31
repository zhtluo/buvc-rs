// src/codec.rs
use ark_bls12_381::{ fr::Fr, G1Projective as G1 };
use ark_serialize::{ CanonicalDeserialize, CanonicalSerialize };
use ethers_core::{ types::{ Address, U256 }, utils::keccak256 };
use eyre::{Result, eyre, };
use std::str::FromStr;
use ark_ff::PrimeField;

pub fn u256_from_dec(s: &str) -> Result<U256> {
    Ok(U256::from_dec_str(s)?)
}

pub fn fr_from_u256(x: U256) -> Fr {
    let mut be = [0u8; 32];
    x.to_big_endian(&mut be);
    Fr::from_be_bytes_mod_order(&be)
}

pub fn fr_from_hex(hex_str: &str) -> Result<Fr> {
    let bytes = hex::decode(hex_str.trim_start_matches("0x"))?;
    let f = Fr::deserialize_compressed(&*bytes).map_err(|_| eyre::eyre!("bad Fr hex"))?;
    Ok(f)
}

pub fn fr_to_hex(f: &Fr) -> String {
    let mut bytes = Vec::new();
    f.serialize_compressed(&mut bytes).unwrap();
    format!("0x{}", hex::encode(bytes))
}

pub fn g1_from_hex(hex_str: &str) -> Result<G1> {
    let bytes = hex::decode(hex_str.trim_start_matches("0x"))?;
    let g = G1::deserialize_compressed(&*bytes).map_err(|_|
        eyre::eyre!("bad G1 hex (cannot deserialize)")
    )?;
    Ok(g)
}

pub fn g1_to_hex(g: &G1) -> String {
    let mut bytes = Vec::new();
    g.serialize_compressed(&mut bytes).unwrap();
    format!("0x{}", hex::encode(bytes))
}

pub fn parse_addr_list(s: &str) -> Result<Vec<Address>> {
    s.split(',')
        .map(|t| Address::from_str(t.trim()).map_err(|e| eyre::eyre!("bad addr '{}': {}", t, e)))
        .collect()
}

pub fn keccak_hex(bytes: &[u8]) -> String {
    format!("0x{}", hex::encode(keccak256(bytes)))
}
