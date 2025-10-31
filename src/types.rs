// src/types.rs
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SingleProof {
    pub index: usize,
    pub address: String,
    pub balance_wei: String,
    pub value_hex: String,
    pub gq_hex: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SnapshotOut {
    pub block_number: u64,
    pub n: usize,
    pub logn: usize,
    pub srs_id: String,
    pub gc_hex: String,
    pub indices: Vec<usize>,
    pub addresses: Vec<String>,
    pub balances_wei: Vec<String>,

    pub single_proofs: Vec<SingleProof>,
    pub aggregated_proof_hex: Option<String>,
    pub verify_multi_ok: Option<bool>,

    pub universe_mode: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct JournalLine {
    pub block_number: u64,
    pub n: usize,
    pub logn: usize,
    pub srs_id: String,
    pub changed_indices: Vec<usize>,
    pub delta_hex: Vec<String>,
    pub gc_hex: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct QueryAtOut {
    pub query_block: u64,
    pub n: usize,
    pub logn: usize,
    pub srs_id: String,
    pub gc_hex: String,
    pub indices: Vec<usize>,
    pub addresses: Vec<String>,
    pub single_proofs: Vec<SingleProof>,
    pub aggregated_proof_hex: String,
    pub verify_multi_ok: bool,
    pub history_engine: String,
}
