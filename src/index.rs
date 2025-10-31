//src/index.rs
use ethers_core::{types::Address, utils::keccak256};
use eyre::{Result, eyre};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, fs, path::Path};

#[derive(Serialize, Deserialize, Default, Debug, Clone)]
pub struct Indexer {
    pub n: usize,
    pub srs_id: String,
    pub map: HashMap<Address, usize>,
    pub rev: HashMap<usize, Address>,
}

impl Indexer {
    pub fn new(n: usize, srs_id: String) -> Self {
        Self { n, srs_id, map: HashMap::new(), rev: HashMap::new() }
    }

    pub fn load(path: &Path) -> Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        let bytes = fs::read(path)?;
        let me: Self = bincode::deserialize(&bytes)?;
        Ok(Some(me))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let bytes = bincode::serialize(self)?;
        fs::write(path, bytes)?;
        Ok(())
    }

    fn seat_of(&self, addr: Address) -> usize {
        // h1 = keccak(addr || srs_id), h2 = keccak(h1 || "CauchySeat") | 1
        let mut pre1 = Vec::with_capacity(20 + self.srs_id.len());
        pre1.extend_from_slice(addr.as_bytes());
        pre1.extend_from_slice(self.srs_id.as_bytes());
        let h1 = keccak256(&pre1);

        let mut pre2 = Vec::with_capacity(32 + 10);
        pre2.extend_from_slice(&h1);
        pre2.extend_from_slice(b"CauchySeat");
        let h2 = keccak256(&pre2);

        let n = self.n as u64;
        let u1 = u64::from_be_bytes(h1[24..32].try_into().unwrap());
        let mut u2 = u64::from_be_bytes(h2[24..32].try_into().unwrap());
        if u2 % 2 == 0 {
            u2 ^= 1;
        }
        for t in 0..self.n as u64 {
            let i = ((u1.wrapping_add(t.wrapping_mul(u2))) % n) as usize;
            if !self.rev.contains_key(&i) || self.rev.get(&i) == Some(&addr) {
                return i;
            }
        }
        (u1 % n) as usize
    }

    pub fn index_for(&mut self, addr: Address) -> usize {
        if let Some(&i) = self.map.get(&addr) {
            return i;
        }
        let i = self.seat_of(addr);
        if !self.rev.contains_key(&i) {
            self.map.insert(addr, i);
            self.rev.insert(i, addr);
        }
        i
    }
}
