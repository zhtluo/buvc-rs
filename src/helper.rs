// src/helper.rs
use ethers_core::types::{ U256, Address, BlockId, BlockNumber };
use ethers_providers::{ Ipc, Provider, Middleware };

use std::str::FromStr;
use std::io::BufRead;

use eyre::Result;
use ark_ff::PrimeField;

/// U256(decimal string) -> U256
pub fn u256_from_dec(s: &str) -> Result<U256> {
    Ok(U256::from_dec_str(s)?)
}

/// U256 -> Fr (BLS12-381)
pub fn fr_from_u256(x: U256) -> ark_bls12_381::Fr {
    let mut be = [0u8; 32];
    x.to_big_endian(&mut be);
    ark_bls12_381::Fr::from_be_bytes_mod_order(&be)
}

pub fn fr_from_hex(hex_str: &str) -> eyre::Result<ark_bls12_381::Fr> {
    let bytes = hex::decode(hex_str.trim_start_matches("0x"))?;
    let f = ark_serialize::CanonicalDeserialize
        ::deserialize_compressed(&*bytes)
        .map_err(|_| eyre::eyre!("bad Fr hex"))?;
    Ok(f)
}

/// Fr -> 0x-hex (compressed)
pub fn fr_to_hex(f: &ark_bls12_381::Fr) -> String {
    let mut bytes = Vec::new();
    ark_serialize::CanonicalSerialize::serialize_compressed(f, &mut bytes).unwrap();
    format!("0x{}", hex::encode(bytes))
}

/// G1 -> 0x-hex (compressed)
pub fn g1_to_hex(g: &ark_bls12_381::G1Projective) -> String {
    let mut bytes = Vec::new();
    ark_serialize::CanonicalSerialize::serialize_compressed(g, &mut bytes).unwrap();
    format!("0x{}", hex::encode(bytes))
}

/// 0x-hex -> G1 (compressed)
pub fn g1_from_hex(hex_str: &str) -> Result<ark_bls12_381::G1Projective> {
    let bytes = hex::decode(hex_str.trim_start_matches("0x"))?;
    let g = ark_serialize::CanonicalDeserialize
        ::deserialize_compressed(&*bytes)
        .map_err(|_| eyre::eyre!("bad gc_hex (cannot deserialize G1)"))?;
    Ok(g)
}

/// Parse comma-separated 0x… addresses
pub fn parse_addr_list(s: &str) -> Result<Vec<Address>> {
    s.split(',')
        .map(|t| Address::from_str(t.trim()).map_err(|e| eyre::eyre!("bad addr '{}': {}", t, e)))
        .collect()
}

/// Connect to Erigon over IPC
pub async fn provider_via_ipc(ipc_path: &str) -> Result<Provider<Ipc>> {
    let ipc_client = Ipc::connect(ipc_path.to_string()).await?;
    Ok(Provider::new(ipc_client))
}

/// Fetch balances for addrs at a block
pub async fn fetch_balances_ipc(
    provider: &Provider<Ipc>,
    addrs: &[Address],
    block_num: u64
) -> Result<Vec<U256>> {
    let bid: BlockId = BlockNumber::Number(block_num.into()).into();
    let mut v = Vec::with_capacity(addrs.len());
    for a in addrs {
        v.push(provider.get_balance(*a, Some(bid)).await?);
    }
    Ok(v)
}

pub fn read_addresses_file(path: &std::path::Path) -> eyre::Result<Vec<Address>> {
    let f = std::fs::File::open(path)?;
    let rd = std::io::BufReader::new(f);
    let mut out = Vec::new();
    for (i, line) in rd.lines().enumerate() {
        let s = line?;
        let s = s.trim();
        if s.is_empty() {
            continue;
        }
        let a = Address::from_str(s).map_err(|e|
            eyre::eyre!("bad addr at line {}: {} ({})", i + 1, s, e)
        )?;
        out.push(a);
    }
    Ok(out)
}
