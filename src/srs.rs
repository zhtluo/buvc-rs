// src/erigon.rs
use crate::codec::keccak_hex;
use crate::vc_context::VcContext;
use crate::vc_parameter::VcParameter;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use eyre::{Result, eyre, bail};
use std::{fs, path::Path};

pub fn load_or_create_srs(path: &Path, logn: usize) -> Result<(VcParameter, String)> {
    if path.exists() {
        let bytes = fs::read(path)?;
        let vp: VcParameter = VcParameter::deserialize_compressed(&*bytes)
            .map_err(|_| eyre::eyre!("SRS file corrupt"))?;
        if vp.logn != logn {
            bail!("SRS logn={} != {}", vp.logn, logn);
        }
        let mut ser = Vec::new();
        vp.serialize_compressed(&mut ser)?;
        let srs_id = keccak_hex(&ser);
        return Ok((vp, srs_id));
    }
    // create
    let mut rng = ark_std::test_rng();
    let (_trap, vp) = VcParameter::new(logn, &mut rng);
    let mut ser = Vec::new();
    vp.serialize_compressed(&mut ser)?;
    fs::write(path, &ser)?;
    let srs_id = keccak_hex(&ser);
    Ok((vp, srs_id))
}

pub fn make_ctx(vp: &VcParameter, logn: usize) -> VcContext {
    VcContext::new(vp, logn)
}
