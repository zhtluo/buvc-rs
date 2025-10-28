
//src/indexer.rs
use std::{ collections::HashMap, fs, path::PathBuf };

use eyre::Result;
use serde::{ Deserialize, Serialize };

use ethers_core::types::Address;
use ethers_core::utils::keccak256;

#[derive(Serialize, Deserialize, Default, Debug)]
pub struct Indexer {
    pub n: usize,
    pub map: HashMap<Address, usize>,
    pub rev: HashMap<usize, Address>,
}

impl Indexer {
    pub fn new(n: usize) -> Self {
        Self { n, map: HashMap::new(), rev: HashMap::new() }
    }

    pub fn load(path: &PathBuf) -> Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        let bytes = fs::read(path)?;
        let me: Self = bincode::deserialize(&bytes)?;
        Ok(Some(me))
    }

    pub fn save(&self, path: &PathBuf) -> Result<()> {
        let bytes = bincode::serialize(self)?;
        fs::write(path, bytes)?;
        Ok(())
    }

    pub fn index_for(&mut self, addr: Address) -> usize {
        if let Some(&i) = self.map.get(&addr) {
            return i;
        }
        let h = keccak256(addr.as_bytes());
        let mut i = (u64::from_be_bytes(h[24..32].try_into().unwrap()) as usize) % self.n;
        while self.rev.contains_key(&i) {
            i = (i + 1) % self.n;
        }
        self.map.insert(addr, i);
        self.rev.insert(i, addr);
        i
    }
}