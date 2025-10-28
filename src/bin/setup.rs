// src/bin/setup.rs
use std::io::Write;
use std::io::BufRead;
use std::path::PathBuf;
use std::str::FromStr;

use clap::{ Parser, Subcommand };
use eyre::{ bail, Result };
use serde_json;

use ethers_core::types::{ Address, BlockId, BlockNumber, U256 };
use ethers_providers::Middleware;

use buvc_rs::helper::{
    fetch_balances_ipc, fr_from_u256, fr_to_hex, g1_from_hex, g1_to_hex,
    parse_addr_list, provider_via_ipc, u256_from_dec, read_addresses_file,
};
use buvc_rs::indexer::Indexer;
use buvc_rs::srs::{ load_or_create_srs, make_ctx };


#[derive(Parser, Debug)]
#[command(name = "setup", about = "Cauchy: init • snapshot(commit) • update(delta+journal)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// One-time init: choose N, create/load SRS, precompute VC ctx, set up index DB
    Init {
        /// log2(N) => N = 2^logn
        #[arg(long, default_value_t = 16usize)]
        logn: usize,

        /// SRS file (pin trusted SRS in prod)
        #[arg(long, default_value = "srs.bin")]
        srs: PathBuf,

        /// Address→index DB (persistent)
        #[arg(long, default_value = "indexer.bin")]
        index_db: PathBuf,

        /// Refuse to create SRS if missing
        #[arg(long, default_value_t = false)]
        no_overwrite_srs: bool,

        /// Reinitialize index DB (DANGEROUS: wipes existing mapping)
        #[arg(long, default_value_t = false)]
        reset_index_db: bool,
    },

    /// First snapshot ("commit"): commit vector at block B for a supplied α set
    Snapshot {
        /// log2(N) — must match the SRS/index DB
        #[arg(long)]
        logn: usize,

        /// SRS file (created by setup)
        #[arg(long, default_value = "srs.bin")]
        srs: PathBuf,

        /// Address→index DB (created by setup)
        #[arg(long, default_value = "indexer.bin")]
        index_db: PathBuf,

        /// Erigon IPC path
        #[arg(long, default_value = "/mydata/erigon/mainnet/erigon.ipc")]
        ipc: String,

        /// Block number to snapshot (e.g., 23665742). If omitted, uses latest.
        #[arg(long)]
        block: Option<u64>,

        /// α as comma-separated 0x… addresses
        #[arg(long)]
        addresses: Option<String>,

        /// α from file (one 0x… per line)
        #[arg(long)]
        addresses_file: Option<PathBuf>,

        /// Also emit per-index proofs for α (default: no proofs, Cauchy-style on-demand)
        #[arg(long, default_value_t = false)]
        prove: bool,

        /// Output JSON
        #[arg(long, default_value = "snapshot_out.json")]
        out: PathBuf,
    },

    /// Advance one block: fetch new balances for the same α, compute deltas, update gc, journal line, next snapshot
    UpdateOnce {
        #[arg(long)]
        logn: usize,
        #[arg(long, default_value = "srs.bin")]
        srs: PathBuf,
        #[arg(long, default_value = "indexer.bin")]
        index_db: PathBuf,
        #[arg(long, default_value = "/mydata/erigon/mainnet/erigon.ipc")]
        ipc: String,

        /// Previous snapshot JSON (from `snapshot` or prior `update-once`)
        #[arg(long, default_value = "snapshot_out.json")]
        prev_snapshot: PathBuf,

        /// New canonical block to advance to
        #[arg(long)]
        block: u64,

        /// If set, update α-witnesses from the previous snapshot using Δ and emit them
        #[arg(long, default_value_t = false)]
        update_proofs: bool,

        /// Append-only journal file (JSON Lines)
        #[arg(long, default_value = "journal.json")]
        journal: PathBuf,

        /// Output new snapshot JSON
        #[arg(long, default_value = "snapshot_out.next.json")]
        out: PathBuf,
    },

    QueryAt {
        /// log2(N) — must match the SRS/index DB
        #[arg(long)]
        logn: usize,

        /// SRS file
        #[arg(long, default_value = "srs.bin")]
        srs: PathBuf,

        /// Address→index DB
        #[arg(long, default_value = "indexer.bin")]
        index_db: PathBuf,

        /// Erigon IPC path (to fetch balances at B for α)
        #[arg(long, default_value = "/mydata/erigon/mainnet/erigon.ipc")]
        ipc: String,

        /// A prior snapshot JSON (block S) that includes α and their per-index proofs
        /// (i.e., created with --prove or after --update-proofs)
        #[arg(long, default_value = "snapshot_out.json")]
        from_snapshot: PathBuf,

        /// Journal JSONL with per-block Δ and gc
        #[arg(long, default_value = "journal.json")]
        journal: PathBuf,

        /// Target block B (must be <= snapshot S)
        #[arg(long)]
        block: u64,

        /// Output JSON
        #[arg(long, default_value = "query_at.out.json")]
        out: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.cmd {
        Cmd::Init { logn, srs, index_db, no_overwrite_srs, reset_index_db } => {
            let n = 1usize << logn;

            // SRS
            let stored = load_or_create_srs(&srs, logn, false)?;

            // VC precompute
            let vc_c = make_ctx(&stored.raw, logn);

            // Index DB
            let indexer = if reset_index_db {
                Indexer::new(n)
            } else if let Some(ix) = Indexer::load(&index_db)? {
                if ix.n != n {
                    bail!("index DB was created for N={}, current N={}", ix.n, n);
                }
                ix
            } else {
                Indexer::new(n)
            };
            indexer.save(&index_db)?;
        }

        Cmd::Snapshot {
            logn,
            srs,
            index_db,
            ipc,
            block,
            addresses,
            addresses_file,
            prove,
            out,
        } => {
            snapshot_ipc(
                logn,
                srs,
                index_db,
                ipc,
                block,
                addresses,
                addresses_file,
                prove,
                out
            ).map(|_| ())?;
        }

        Cmd::UpdateOnce {
            logn,
            srs,
            index_db,
            ipc,
            prev_snapshot,
            block,
            update_proofs,
            journal,
            out,
        } =>
            update_once(
                logn,
                srs,
                index_db,
                ipc,
                prev_snapshot,
                block,
                update_proofs,
                journal,
                out
            ).map(|_| ())?,

        Cmd::QueryAt { logn, srs, index_db, ipc, from_snapshot, journal, block, out } =>
            query_at(logn, srs, index_db, ipc, from_snapshot, journal, block, out).map(|_| ())?,
    }

    Ok(())
}

#[derive(serde::Deserialize)]
struct InSnapshot {
    block_number: u64,
    n: usize,
    logn: usize,
    srs_id: String,
    gc_hex: String,
    indices: Vec<usize>,
    addresses: Vec<String>,
    balances_wei: Vec<String>,
    single_proofs: Vec<serde_json::Value>, // not needed unless --update-proofs
    aggregated_proof_hex: Option<String>,
    verify_multi_ok: Option<bool>,
}

fn snapshot_ipc(
    logn: usize,
    srs: PathBuf,
    index_db: PathBuf,
    ipc: String,
    block: Option<u64>,
    addresses: Option<String>,
    addresses_file: Option<PathBuf>,
    prove: bool,
    out: PathBuf
) -> eyre::Result<()> {
    tokio::runtime::Runtime::new()?.block_on(async move {
        let n = 1usize << logn;

        // SRS + context
        let stored = load_or_create_srs(&srs, logn, false)?;
        if stored.logn != logn {
            bail!("SRS logn={} != {}", stored.logn, logn);
        }
        let vc_c = make_ctx(&stored.raw, logn);

        // Index DB
        let Some(mut indexer) = Indexer::load(&index_db)? else {
            bail!("index DB {} not found; run setup init first", index_db.display());
        };
        if indexer.n != n {
            bail!("index DB N={} != {}", indexer.n, n);
        }

        // α must be supplied (Cauchy: α comes from policy)
        let alpha_addrs: Vec<Address> = if let Some(f) = addresses_file {
            read_addresses_file(&f)?
        } else if let Some(list) = addresses {
            parse_addr_list(&list)?
        } else {
            bail!("α not provided. Use --addresses or --addresses-file.");
        };
        if alpha_addrs.len() > n {
            bail!("α size {} exceeds N={}", alpha_addrs.len(), n);
        }

        // connect to IPC
        let provider = provider_via_ipc(&ipc).await?;

        // pick block
        let block_num = if let Some(bn) = block {
            let bid: BlockId = BlockNumber::Number(bn.into()).into();
            let _ = provider
                .get_block(bid).await?
                .ok_or_else(|| eyre::eyre!("block {} not found", bn))?;
            bn
        } else {
            provider.get_block_number().await?.as_u64()
        };

        // fetch α balances at block
        let alpha_balances = fetch_balances_ipc(&provider, &alpha_addrs, block_num).await?;

        // build full length-N vector (zeros elsewhere)
        let mut v = vec![ark_bls12_381::Fr::from(0u64); n];
        let mut alpha_indices = Vec::<usize>::with_capacity(alpha_addrs.len());
        let mut alpha_values = Vec::<ark_bls12_381::Fr>::with_capacity(alpha_addrs.len());
        let mut alpha_addr_hex = Vec::<String>::with_capacity(alpha_addrs.len());
        let mut alpha_bal_str = Vec::<String>::with_capacity(alpha_addrs.len());

        for (addr, bal) in alpha_addrs.iter().zip(alpha_balances.iter()) {
            let idx = indexer.index_for(*addr); // stable seat
            let fr = fr_from_u256(*bal);
            v[idx] = fr;
            alpha_indices.push(idx);
            alpha_values.push(fr);
            alpha_addr_hex.push(format!("{:#x}", addr));
            alpha_bal_str.push(bal.to_string());
        }
        // persist any new seat assignments
        indexer.save(&index_db)?;

        // commitment (and optionally, proofs)
        let (gc, gq_all) = vc_c.build_commitment(&v);

        // extract α proofs only if requested
        #[derive(serde::Serialize)]
        struct SingleProof {
            index: usize,
            address: String,
            balance_wei: String,
            value_hex: String,
            gq_hex: String,
        }
        let single_proofs = if prove {
            let mut out = Vec::<SingleProof>::with_capacity(alpha_indices.len());
            for (k, &idx) in alpha_indices.iter().enumerate() {
                out.push(SingleProof {
                    index: idx,
                    address: alpha_addr_hex[k].clone(),
                    balance_wei: alpha_bal_str[k].clone(),
                    value_hex: fr_to_hex(&alpha_values[k]),
                    gq_hex: g1_to_hex(&gq_all[idx]),
                });
            }
            out
        } else {
            Vec::new()
        };

        // optional α-aggregate verification if proofs emitted
        let (agg_hex, ok_flag) = if prove {
            let gq_alpha: Vec<_> = alpha_indices
                .iter()
                .map(|&i| gq_all[i])
                .collect();
            let gq_agg = vc_c.aggregate_proof(&alpha_indices, &gq_alpha);
            let ok = vc_c.verify_multi(&stored.raw, gc, &alpha_indices, &alpha_values, gq_agg);
            (Some(g1_to_hex(&gq_agg)), Some(ok))
        } else {
            (None, None)
        };

        // output JSON
        #[derive(serde::Serialize)]
        struct Out {
            block_number: u64,
            n: usize,
            logn: usize,
            srs_id: String,
            gc_hex: String,
            indices: Vec<usize>,
            addresses: Vec<String>,
            balances_wei: Vec<String>,
            single_proofs: Vec<SingleProof>,
            aggregated_proof_hex: Option<String>,
            verify_multi_ok: Option<bool>,
        }

        let out_payload = Out {
            block_number: block_num,
            n,
            logn,
            srs_id: stored.srs_id.clone(),
            gc_hex: g1_to_hex(&gc),
            indices: alpha_indices,
            addresses: alpha_addr_hex,
            balances_wei: alpha_bal_str,
            single_proofs,
            aggregated_proof_hex: agg_hex,
            verify_multi_ok: ok_flag,
        };

        std::fs::write(&out, serde_json::to_vec_pretty(&out_payload)?)?;
        eprintln!("snapshot written to {}", out.display());
        Ok(())
    })
}

fn update_once(
    logn: usize,
    srs: PathBuf,
    index_db: PathBuf,
    ipc: String,
    prev_snapshot: PathBuf,
    new_block: u64,
    update_proofs: bool,
    journal: PathBuf,
    out: PathBuf
) -> eyre::Result<()> {
    tokio::runtime::Runtime::new()?.block_on(async move {
        let n = 1usize << logn;

        // SRS + context
        let stored = load_or_create_srs(&srs, logn, false)?;
        if stored.logn != logn {
            bail!("SRS logn={} != {}", stored.logn, logn);
        }
        let vc_c = make_ctx(&stored.raw, logn);

        // Index DB
        let Some(_indexer) = Indexer::load(&index_db)? else {
            bail!("index DB {} not found; run setup init first", index_db.display());
        };
        if _indexer.n != n {
            bail!("index DB N={} != {}", _indexer.n, n);
        }

        // Previous snapshot (reuse α set + old balances + previous gc)
        let snap_bytes = std::fs::read(&prev_snapshot)?;
        let prev: InSnapshot = serde_json::from_slice(&snap_bytes)?;
        if prev.logn != logn {
            bail!("prev snapshot logn={} != {}", prev.logn, logn);
        }
        if prev.n != n {
            bail!("prev snapshot N={} != {}", prev.n, n);
        }
        if prev.srs_id != stored.srs_id {
            bail!("SRS id mismatch: {} vs {}", prev.srs_id, stored.srs_id);
        }

        let alpha_indices = prev.indices.clone();
        let alpha_addrs: Vec<Address> = prev.addresses
            .iter()
            .map(|s| Address::from_str(s))
            .collect::<Result<_, _>>()?;

        // IPC
        let provider = provider_via_ipc(&ipc).await?;

        // New balances at new_block
        let new_balances = fetch_balances_ipc(&provider, &alpha_addrs, new_block).await?;
        let old_balances: Vec<U256> = prev.balances_wei
            .iter()
            .map(|s| u256_from_dec(s))
            .collect::<Result<_, _>>()?;

        // Compute deltas only where changed; also collect new α values for verification/output
        let mut beta = Vec::<usize>::new();
        let mut delta_fr = Vec::<ark_bls12_381::Fr>::new();
        let mut alpha_values_new = Vec::<ark_bls12_381::Fr>::with_capacity(alpha_indices.len());
        for (&idx, (new_u, old_u)) in alpha_indices
            .iter()
            .zip(new_balances.iter().zip(old_balances.iter())) {
            let old_fr = fr_from_u256(*old_u);
            let new_fr = fr_from_u256(*new_u);
            alpha_values_new.push(new_fr);
            if new_u != old_u {
                beta.push(idx);
                delta_fr.push(new_fr - old_fr); // Δ = new - old
            }
        }

        // Rehydrate previous commitment and apply deltas to get new gc
        let mut gc_new = g1_from_hex(&prev.gc_hex)?;
        for (&i, &d) in beta.iter().zip(delta_fr.iter()) {
            gc_new = vc_c.update_commitment(gc_new, i, d);
        }

        // Journal append: pin invariants and record Δ
        #[derive(serde::Serialize)]
        struct JLine<'a> {
            block_number: u64,
            n: usize,
            logn: usize,
            srs_id: String,
            changed_indices: &'a [usize],
            delta_hex: Vec<String>,
            gc_hex: String,
        }
        let delta_hex: Vec<String> = delta_fr
            .iter()
            .map(|f| fr_to_hex(f))
            .collect();
        let gc_hex = g1_to_hex(&gc_new);
        {
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&journal)?;
            writeln!(
                f,
                "{}",
                serde_json::to_string(
                    &(JLine {
                        block_number: new_block,
                        n,
                        logn,
                        srs_id: stored.srs_id.clone(),
                        changed_indices: &beta,
                        delta_hex,
                        gc_hex: gc_hex.clone(),
                    })
                )?
            )?;
        }

        // ============ OPTIONAL: batch-update α-witnesses using Cauchy Δ list ============
        // Only if requested AND previous snapshot actually carried α proofs
        #[derive(serde::Serialize)]
        struct SingleProof {
            index: usize,
            address: String,
            balance_wei: String,
            value_hex: String,
            gq_hex: String,
        }

        let (single_proofs, aggregated_proof_hex, verify_multi_ok) = if update_proofs {
            // Build a map from index -> previous witness (G1) taken from prev.single_proofs
            use std::collections::HashMap;
            let mut prev_gq_by_index: HashMap<usize, ark_bls12_381::G1Projective> = HashMap::new();
            for entry in &prev.single_proofs {
                // tolerate exact schema used at snapshot: { index, gq_hex, ... }
                let idx = entry
                    .get("index")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| eyre::eyre!("prev.single_proofs[*].index missing"))? as usize;
                let gq_hex = entry
                    .get("gq_hex")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| eyre::eyre!("prev.single_proofs[*].gq_hex missing"))?;
                prev_gq_by_index.insert(idx, g1_from_hex(gq_hex)?);
            }

            // Require all α witnesses to be present if we’re updating proofs
            if alpha_indices.iter().any(|i| !prev_gq_by_index.contains_key(i)) {
                bail!(
                    "--update-proofs requires previous snapshot to include α proofs for all indices"
                );
            }

            // Gather witnesses in α-order
            let old_gq_alpha: Vec<_> = alpha_indices
                .iter()
                .map(|i| *prev_gq_by_index.get(i).unwrap())
                .collect();

            // Apply the Δ-list to witnesses (this is Cauchy’s maintenance step)
            let updated_gq_alpha = vc_c.update_witnesses_batch(
                &alpha_indices,
                &old_gq_alpha,
                &beta,
                &delta_fr
            );

            // Aggregate + verify multi (against gc_new, values at α)
            let gq_agg = vc_c.aggregate_proof(&alpha_indices, &updated_gq_alpha);
            let ok = vc_c.verify_multi(&stored.raw, gc_new, &alpha_indices, &alpha_values_new, gq_agg);


            // Emit updated per-index proofs
            let proofs: Vec<SingleProof> = alpha_indices
                .iter()
                .enumerate()
                .map(|(k, &idx)| SingleProof {
                    index: idx,
                    address: format!("{:#x}", alpha_addrs[k]),
                    balance_wei: new_balances[k].to_string(),
                    value_hex: fr_to_hex(&alpha_values_new[k]),
                    gq_hex: g1_to_hex(&updated_gq_alpha[k]),
                })
                .collect();

            (proofs, Some(g1_to_hex(&gq_agg)), Some(ok))
        } else {
            (Vec::<SingleProof>::new(), None, None)
        };
        // ===============================================================================

        // Emit next snapshot
        #[derive(serde::Serialize)]
        struct Out {
            block_number: u64,
            n: usize,
            logn: usize,
            srs_id: String,
            gc_hex: String,
            indices: Vec<usize>,
            addresses: Vec<String>,
            balances_wei: Vec<String>,
            single_proofs: Vec<SingleProof>, // updated if --update-proofs
            aggregated_proof_hex: Option<String>,
            verify_multi_ok: Option<bool>,
        }
        let out_payload = Out {
            block_number: new_block,
            n,
            logn,
            srs_id: stored.srs_id.clone(),
            gc_hex,
            indices: prev.indices,
            addresses: prev.addresses,
            balances_wei: new_balances
                .iter()
                .map(|u| u.to_string())
                .collect(),
            single_proofs,
            aggregated_proof_hex,
            verify_multi_ok,
        };
        std::fs::write(&out, serde_json::to_vec_pretty(&out_payload)?)?;
        eprintln!("update-once: journal→ {}, next snapshot→ {}", journal.display(), out.display());
        Ok(())
    })
}

#[derive(serde::Deserialize)]
struct JournalLine {
    block_number: u64,
    n: usize,
    logn: usize,
    srs_id: String,
    changed_indices: Vec<usize>,
    delta_hex: Vec<String>,
    gc_hex: String,
}

#[derive(serde::Serialize)]
struct QueryOutSingleProof {
    index: usize,
    address: String,
    balance_wei: String,
    value_hex: String,
    gq_hex: String,
}

fn query_at(
    logn: usize,
    srs: PathBuf,
    index_db: PathBuf,
    ipc: String,
    from_snapshot: PathBuf,
    journal: PathBuf,
    target_block: u64,
    out: PathBuf
) -> eyre::Result<()> {
    tokio::runtime::Runtime::new()?.block_on(async move {
        let n = 1usize << logn;

        // SRS + context
        let stored = load_or_create_srs(&srs, logn, false)?;
        if stored.logn != logn {
            bail!("SRS logn={} != {}", stored.logn, logn);
        }
        let vc_c = make_ctx(&stored.raw, logn);

        // Index DB (sanity)
        let Some(_indexer) = Indexer::load(&index_db)? else {
            bail!("index DB {} not found; run setup init first", index_db.display());
        };
        if _indexer.n != n {
            bail!("index DB N={} != {}", _indexer.n, n);
        }

        // Load snapshot S (must include α + per-index proofs)
        let snap_bytes = std::fs::read(&from_snapshot)?;
        let snap: InSnapshot = serde_json::from_slice(&snap_bytes)?;
        if snap.logn != logn || snap.n != n || snap.srs_id != stored.srs_id {
            bail!("snapshot invariants mismatch (logn/N/srs_id)");
        }
        let s_block = snap.block_number;
        if target_block > s_block {
            bail!("target block {} > snapshot block {}", target_block, s_block);
        }
        if snap.single_proofs.is_empty() {
            bail!(
                "from_snapshot has no per-index proofs; re-create it with --prove or via --update-proofs"
            );
        }

        // Parse α from snapshot
        let alpha_indices: Vec<usize> = snap.indices.clone();
        let alpha_addrs: Vec<Address> = snap.addresses
            .iter()
            .map(|s| Address::from_str(s))
            .collect::<Result<_, _>>()?;
        // Old witnesses gq( at S ) in α-order, and values at S (Fr) for verification
        use std::collections::HashMap;
        let mut gq_by_index = HashMap::<usize, ark_bls12_381::G1Projective>::new();
        let mut valS_by_index = HashMap::<usize, ark_bls12_381::Fr>::new();

        for (k, sp) in snap.single_proofs.iter().enumerate() {
            let idx = sp
                .get("index")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| eyre::eyre!("single_proofs[*].index missing"))? as usize;
            let gq_hex = sp
                .get("gq_hex")
                .and_then(|v| v.as_str())
                .ok_or_else(|| eyre::eyre!("single_proofs[*].gq_hex missing"))?;
            gq_by_index.insert(idx, g1_from_hex(gq_hex)?);

            // value_hex preferred if present (exact), else derive from balances_wei
            if let Some(vh) = sp.get("value_hex").and_then(|v| v.as_str()) {
                // re-use fr hex parsing through helper: fr_from_u256 won't parse hex; we will parse via ark if needed.
                // Simpler: we also have balances_wei for α in `snap.balances_wei` aligned to indices order.
                // We'll fill vals from balances_wei below to keep alignment with prior snapshots.
            }
        }
        // Values at S for α (Fr), aligned with alpha_indices order
        let mut alpha_values_S = Vec::<ark_bls12_381::Fr>::with_capacity(alpha_indices.len());
        for (k, idx) in alpha_indices.iter().enumerate() {
            // balances_wei is aligned to alpha_indices order
            let u = u256_from_dec(&snap.balances_wei[k])?;
            alpha_values_S.push(fr_from_u256(u));
            valS_by_index.insert(*idx, fr_from_u256(u));
        }

        // Rehydrate gc at S
        let gc_S = g1_from_hex(&snap.gc_hex)?;

        // Load journal and collect entries (B, S]
        let file = std::fs::File::open(&journal)?;
        let reader = std::io::BufReader::new(file);
        let mut entries = Vec::<JournalLine>::new();
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let j: JournalLine = serde_json::from_str(&line)?;
            if j.srs_id != stored.srs_id || j.n != n || j.logn != logn {
                continue; // ignore other shards / configs
            }
            if j.block_number > s_block || j.block_number <= target_block {
                continue; // we need (target_block, s_block]
            }
            entries.push(j);
        }
        // We will **aggregate** all Δ across (B, S] and apply **once** with negative sign to rewind.
        // This is linear in Δ and matches Cauchy’s witness/commitment update linearity.
        let mut agg_map = HashMap::<usize, ark_bls12_381::Fr>::new(); // idx -> sum(-Δ)
        for e in entries {
            for (idx, dh) in e.changed_indices.into_iter().zip(e.delta_hex.into_iter()) {
                let d_fr = buvc_rs::helper::fr_from_hex(&dh)?;
                *agg_map.entry(idx).or_insert_with(|| ark_bls12_381::Fr::from(0u64)) -= d_fr;
            }
        }
        let (beta_rewind, value_rewind): (Vec<_>, Vec<_>) = agg_map.into_iter().unzip();
        // Sort by index for deterministic batch update
        let mut pairs: Vec<(usize, ark_bls12_381::Fr)> = beta_rewind
            .into_iter()
            .zip(value_rewind.into_iter())
            .collect();
        pairs.sort_by_key(|p| p.0);
        let (beta_rewind, value_rewind): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();

        // Compute gc at B: gc_B = gc_S updated by all rewinding deltas
        let mut gc_B = gc_S;
        for (&i, &dneg) in beta_rewind.iter().zip(value_rewind.iter()) {
            if dneg != ark_bls12_381::Fr::from(0u64) {
                gc_B = vc_c.update_commitment(gc_B, i, dneg);
            }
        }

        // Rewind α witnesses from S to B with a single batch
        let old_gq_alpha: Vec<_> = alpha_indices
            .iter()
            .map(|i| *gq_by_index.get(i).expect("missing gq in snapshot"))
            .collect();
        let gq_alpha_B = if beta_rewind.is_empty() {
            old_gq_alpha.clone()
        } else {
            vc_c.update_witnesses_batch(&alpha_indices, &old_gq_alpha, &beta_rewind, &value_rewind)
        };

        // Fetch α balances at block B (authoritative values for verification & output)
        let provider = provider_via_ipc(&ipc).await?;
        let balances_B = fetch_balances_ipc(&provider, &alpha_addrs, target_block).await?;
        let values_B: Vec<_> = balances_B
            .iter()
            .map(|u| fr_from_u256(*u))
            .collect();

        // Verify multi against gc_B (safety belt)
        let gq_agg_B = vc_c.aggregate_proof(&alpha_indices, &gq_alpha_B);
        let ok = vc_c.verify_multi(&stored.raw, gc_B, &alpha_indices, &values_B, gq_agg_B);


        // Emit output (per-index proofs at B + aggregate)
        let proofs_B: Vec<QueryOutSingleProof> = alpha_indices
            .iter()
            .enumerate()
            .map(|(k, &idx)| QueryOutSingleProof {
                index: idx,
                address: format!("{:#x}", alpha_addrs[k]),
                balance_wei: balances_B[k].to_string(),
                value_hex: fr_to_hex(&values_B[k]),
                gq_hex: g1_to_hex(&gq_alpha_B[k]),
            })
            .collect();

        #[derive(serde::Serialize)]
        struct QueryOut {
            query_block: u64,
            n: usize,
            logn: usize,
            srs_id: String,
            gc_hex: String, // gc at B
            indices: Vec<usize>,
            addresses: Vec<String>,
            single_proofs: Vec<QueryOutSingleProof>,
            aggregated_proof_hex: String,
            verify_multi_ok: bool,
        }
        let out_payload = QueryOut {
            query_block: target_block,
            n,
            logn,
            srs_id: stored.srs_id.clone(),
            gc_hex: g1_to_hex(&gc_B),
            indices: alpha_indices,
            addresses: snap.addresses, // same α ordering as snapshot
            single_proofs: proofs_B,
            aggregated_proof_hex: g1_to_hex(&gq_agg_B),
            verify_multi_ok: ok,
        };
        std::fs::write(&out, serde_json::to_vec_pretty(&out_payload)?)?;
        eprintln!("query-at: wrote {}", out.display());
        Ok(())
    })
}

