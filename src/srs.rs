// src/srs.rs
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use eyre::{bail, Result};
use std::{fs, path::Path};
use ethers_core::utils::keccak256;


use crate::vc_parameter::VcParameter; // rename crate/module path as appropriate
use crate::vc_context::VcContext;
#[derive(Clone)]
pub struct StoredSrs {
    pub logn: usize,
    pub srs_id: String,           // keccak(serialized VcParameter)
    pub raw: VcParameter,
}

pub fn load_or_create_srs<P: AsRef<Path>>(
    path: P,
    logn: usize,
    no_overwrite: bool,
) -> Result<StoredSrs> {
    let p = path.as_ref();
    if p.exists() {
        let bytes = fs::read(p)?;
        let vp: VcParameter = CanonicalDeserialize::deserialize_compressed(&*bytes)
            .map_err(|_| eyre::eyre!("SRS file corrupt"))?;
        if vp.logn != logn {
            bail!("SRS logn={} != {}", vp.logn, logn);
        }
        let mut ser = Vec::new();
        vp.serialize_compressed(&mut ser)?;
        let h = keccak256(&ser);
        return Ok(StoredSrs {
            logn: vp.logn,
            srs_id: format!("0x{}", hex::encode(h)),
            raw: vp,
        });
    }

    if no_overwrite {
        bail!("SRS missing and --no-overwrite-srs set");
    }

    // Deterministic only if you provide the same seed; for trusted setup you should persist the file once.
    let mut rng = ark_std::test_rng(); // or plug your own seeded RNG if you want reproducible creation
    let (_trapdoor, vp) = VcParameter::new(logn, &mut rng);

    let mut ser = Vec::new();
    vp.serialize_compressed(&mut ser)?;
    fs::write(p, &ser)?;

    let h = keccak256(&ser);
    Ok(StoredSrs {
        logn,
        srs_id: format!("0x{}", hex::encode(h)),
        raw: vp,
    })
    
}

pub fn make_ctx(vp: &VcParameter, logn: usize) -> VcContext {
    VcContext::new(vp, logn)
}
