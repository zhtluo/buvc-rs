use buvc_rs::codec::{fr_from_hex, fr_from_u256, fr_to_hex, g1_from_hex, g1_to_hex, parse_addr_list, u256_from_dec};
use buvc_rs::erigon::{collect_touched_accounts, fetch_balances_ipc, provider_via_ipc};
use buvc_rs::index::Indexer;
use buvc_rs::journal::{already_pinned_block, append_line, iter_lines_filtered, pinned_gc_at};
use buvc_rs::srs::{load_or_create_srs, make_ctx};
use buvc_rs::types::{JournalLine, QueryAtOut, SingleProof, SnapshotOut};

use ark_bls12_381::{fr::Fr, G1Projective as G1};
use clap::{Parser, Subcommand};

use eyre::{Result, eyre, bail};
use ethers_core::types::{Address, BlockId, BlockNumber, U256};
use ethers_providers::Middleware;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::io::BufRead;
use std::str::FromStr;

#[derive(Parser, Debug)]
#[command(name = "cauchy-runner", about = "Cauchy: init • snapshot • advance • query-at")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    Init {
        #[arg(long)]
        logn: usize,
        #[arg(long, default_value = "srs.bin")]
        srs: PathBuf,
        #[arg(long, default_value = "index.bin")]
        index_db: PathBuf,
        #[arg(long, default_value_t = false)]
        reset_index_db: bool,
    },
    Snapshot {
        #[arg(long)]
        logn: usize,
        #[arg(long, default_value = "srs.bin")]
        srs: PathBuf,
        #[arg(long, default_value = "index.bin")]
        index_db: PathBuf,
        #[arg(long)]
        ipc: String,
        #[arg(long)]
        block: Option<u64>,

        #[arg(long)]
        addresses: Option<String>,
        #[arg(long)]
        addresses_file: Option<PathBuf>,

        #[arg(long, default_value = "touched")]
        universe: String, // global | touched | alpha
        #[arg(long)]
        universe_file: Option<PathBuf>,

        #[arg(long, default_value_t = false)]
        prove: bool,
        #[arg(long, default_value = "snapshot.json")]
        out: PathBuf,
    },
    Advance {
        #[arg(long)]
        logn: usize,
        #[arg(long, default_value = "srs.bin")]
        srs: PathBuf,
        #[arg(long, default_value = "index.bin")]
        index_db: PathBuf,
        #[arg(long)]
        ipc: String,

        #[arg(long, default_value = "snapshot.json")]
        from: PathBuf,
        #[arg(long)]
        block: u64,

        #[arg(long, default_value = "journal.jsonl")]
        journal: PathBuf,

        #[arg(long, default_value_t = true)]
        update_proofs: bool,

        #[arg(long, default_value = "snapshot.next.json")]
        out: PathBuf,
    },
    QueryAt {
        #[arg(long)]
        logn: usize,
        #[arg(long, default_value = "srs.bin")]
        srs: PathBuf,
        #[arg(long, default_value = "index.bin")]
        index_db: PathBuf,
        #[arg(long)]
        ipc: String,

        #[arg(long, default_value = "snapshot.json")]
        from: PathBuf,
        #[arg(long, default_value = "journal.jsonl")]
        journal: PathBuf,

        #[arg(long)]
        block: u64,

        #[arg(long, default_value = "query_at.json")]
        out: PathBuf,
    },
}

fn main() -> Result<()> {
    color_eyre::install().ok();
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Init { logn, srs, index_db, reset_index_db } => cmd_init(logn, srs, index_db, reset_index_db),
        Cmd::Snapshot { logn, srs, index_db, ipc, block, addresses, addresses_file, universe, universe_file, prove, out } =>
            cmd_snapshot(logn, srs, index_db, ipc, block, addresses, addresses_file, universe, universe_file, prove, out),
        Cmd::Advance { logn, srs, index_db, ipc, from, block, journal, update_proofs, out } =>
            cmd_advance(logn, srs, index_db, ipc, from, block, journal, update_proofs, out),
        Cmd::QueryAt { logn, srs, index_db, ipc, from, journal, block, out } =>
            cmd_query_at(logn, srs, index_db, ipc, from, journal, block, out),
    }
}

fn cmd_init(logn: usize, srs_path: PathBuf, index_db: PathBuf, reset_index_db: bool) -> Result<()> {
    let n = 1usize << logn;
    let (_vp, srs_id) = load_or_create_srs(&srs_path, logn)?;
    let idx = if reset_index_db { Indexer::new(n, srs_id.clone()) }
    else if let Some(ix) = Indexer::load(&index_db)? {
        if ix.n != n { bail!("index DB N={} != {}", ix.n, n); }
        if ix.srs_id != srs_id { bail!("index DB srs_id mismatch"); }
        ix
    } else {
        Indexer::new(n, srs_id.clone())
    };
    idx.save(&index_db)?;
    eprintln!("init: N={}, srs_id={}", n, srs_id);
    Ok(())
}

fn read_addresses_file(path: &std::path::Path) -> eyre::Result<Vec<Address>> {
    let f = std::fs::File::open(path)?;
    let rd = std::io::BufReader::new(f);
    let mut out = Vec::new();
    for (i, line) in rd.lines().enumerate() {
        let s = line?;
        let s = s.trim();
        if s.is_empty() { continue; }
        let a = Address::from_str(s)
            .map_err(|e| eyre::eyre!("bad addr at line {}: {} ({})", i + 1, s, e))?;
        out.push(a);
    }
    Ok(out)
}

fn cmd_snapshot(
    logn: usize,
    srs: PathBuf,
    index_db: PathBuf,
    ipc: String,
    block: Option<u64>,
    addresses: Option<String>,
    addresses_file: Option<PathBuf>,
    universe: String,
    universe_file: Option<PathBuf>,
    prove: bool,
    out: PathBuf,
) -> Result<()> {
    tokio::runtime::Runtime::new()?.block_on(async move {
        let n = 1usize << logn;
        let (vp, srs_id) = load_or_create_srs(&srs, logn)?;
        let ctx = make_ctx(&vp, logn);

        let Some(mut indexer) = Indexer::load(&index_db)? else { bail!("index DB missing"); };
        if indexer.n != n || indexer.srs_id != srs_id { bail!("index DB != SRS"); }

        // α addresses input
        let alpha_addrs = if let Some(f) = addresses_file {
            read_addresses_file(&f)?
        } else if let Some(list) = addresses {
            parse_addr_list(&list)?
        } else {
            bail!("provide --addresses or --addresses-file");
        };
        if alpha_addrs.len() > n { bail!("|α|={} exceeds N={}", alpha_addrs.len(), n); }

        let provider = provider_via_ipc(&ipc).await?;
        let block_num = if let Some(bn) = block {
            let bid: BlockId = BlockNumber::Number(bn.into()).into();
            provider.get_block(bid).await?.ok_or_else(|| eyre::eyre!("block {} not found", bn))?;
            bn
        } else {
            provider.get_block_number().await?.as_u64()
        };

        // Build V
        let mut V = vec![Fr::from(0u64); n];

        let alpha_bal = fetch_balances_ipc(&provider, &alpha_addrs, block_num).await?;
        match universe.to_lowercase().as_str() {
            "alpha" => {
                for (a, u) in alpha_addrs.iter().zip(alpha_bal.iter()) {
                    let i = indexer.index_for(*a);
                    V[i] = fr_from_u256(*u);
                }
            }
            "touched" => {
                let touched = collect_touched_accounts(&provider, block_num).await
                    .map_err(|_| eyre::eyre!("enable debug tracer or use --universe alpha/global"))?;
                let mut U: HashSet<Address> = alpha_addrs.iter().copied().collect();
                U.extend(touched.into_iter());
                for a in U {
                    let i = indexer.index_for(a);
                    let bal = fetch_balances_ipc(&provider, &[a], block_num).await?[0];
                    V[i] = fr_from_u256(bal);
                }
            }
            "global" => {
                let uf = universe_file.ok_or_else(|| eyre::eyre!("--universe-file required"))?;
                for a in read_addresses_file(&uf)? {
                    let i = indexer.index_for(a);
                    let bal = fetch_balances_ipc(&provider, &[a], block_num).await?[0];
                    V[i] = fr_from_u256(bal);
                }
            }
            _ => bail!("--universe = global | touched | alpha"),
        }
        indexer.save(&index_db)?;

        // Commit
        let (gc, gq_all) = ctx.build_commitment(&V);

        // α metadata aligned
        let mut alpha_idx = Vec::<usize>::with_capacity(alpha_addrs.len());
        let mut alpha_vals = Vec::<Fr>::with_capacity(alpha_addrs.len());
        let mut alpha_addr_hex = Vec::<String>::with_capacity(alpha_addrs.len());
        let mut alpha_bal_str = Vec::<String>::with_capacity(alpha_addrs.len());
        for (a, u) in alpha_addrs.iter().zip(alpha_bal.iter()) {
            let i = indexer.index_for(*a);
            alpha_idx.push(i);
            alpha_vals.push(fr_from_u256(*u));
            alpha_addr_hex.push(format!("{:#x}", a));
            alpha_bal_str.push(u.to_string());
        }

        let single_proofs: Vec<SingleProof> = if prove {
            alpha_idx
                .iter()
                .enumerate()
                .map(|(k, &i)| SingleProof {
                    index: i,
                    address: alpha_addr_hex[k].clone(),
                    balance_wei: alpha_bal_str[k].clone(),
                    value_hex: fr_to_hex(&alpha_vals[k]),
                    gq_hex: g1_to_hex(&gq_all[i]),
                })
                .collect()
        } else { Vec::new() };

        let (agg_hex, ok_flag) = if prove {
            let gq_alpha: Vec<G1> = alpha_idx.iter().map(|&i| gq_all[i]).collect();
            let gq_agg = ctx.aggregate_proof(&alpha_idx, &gq_alpha);
            let ok = ctx.verify_multi(&vp, gc, &alpha_idx, &alpha_vals, gq_agg);
            (Some(g1_to_hex(&gq_agg)), Some(ok))
        } else { (None, None) };

        let out_json = SnapshotOut {
            block_number: block_num,
            n,
            logn,
            srs_id: srs_id.clone(),
            gc_hex: g1_to_hex(&gc),
            indices: alpha_idx,
            addresses: alpha_addr_hex,
            balances_wei: alpha_bal_str,
            single_proofs,
            aggregated_proof_hex: agg_hex,
            verify_multi_ok: ok_flag,
            universe_mode: universe,
        };
        fs::write(out, serde_json::to_vec_pretty(&out_json)?)?;
        eprintln!("snapshot @{}", block_num);
        Ok(())
    })
}

fn cmd_advance(
    logn: usize,
    srs: PathBuf,
    index_db: PathBuf,
    ipc: String,
    from_snapshot: PathBuf,
    new_block: u64,
    journal_path: PathBuf,
    update_proofs: bool,
    out: PathBuf,
) -> Result<()> {
    tokio::runtime::Runtime::new()?.block_on(async move {
        let n = 1usize << logn;
        let (vp, srs_id) = load_or_create_srs(&srs, logn)?;
        let ctx = make_ctx(&vp, logn);

        let Some(mut indexer) = Indexer::load(&index_db)? else { bail!("index DB missing"); };
        if indexer.n != n || indexer.srs_id != srs_id { bail!("index DB != SRS"); }

        let prev: SnapshotOut = serde_json::from_slice(&fs::read(&from_snapshot)?)?;
        if prev.logn != logn || prev.n != n || prev.srs_id != srs_id {
            bail!("snapshot invariants mismatch");
        }

        let alpha_indices = prev.indices.clone();
        let alpha_addrs: Vec<Address> = prev
            .addresses
            .iter()
            .map(|s| Address::from_str(s))
            .collect::<Result<_, _>>()?;
        let old_bal_alpha: Vec<U256> = prev
            .balances_wei
            .iter()
            .map(|s| u256_from_dec(s))
            .collect::<Result<_, _>>()?;
        let gc_prev = g1_from_hex(&prev.gc_hex)?;
        let prev_block = prev.block_number;

        let provider = provider_via_ipc(&ipc).await?;

        // α diffs
        let new_bal_alpha = fetch_balances_ipc(&provider, &alpha_addrs, new_block).await?;
        let mut changed = HashSet::<Address>::new();
        for (a, (ou, nu)) in alpha_addrs.iter().zip(old_bal_alpha.iter().zip(new_bal_alpha.iter())) {
            if ou != nu {
                changed.insert(*a);
            }
        }
        // Add touched
        let touched = collect_touched_accounts(&provider, new_block).await
            .map_err(|_| eyre::eyre!("enable debug tracer for full Δ; no alpha-only here"))?;
        changed.extend(touched.into_iter());

        // Build Δ
        async fn bal_at(p: &ethers_providers::Provider<ethers_providers::Ipc>, a: Address, b: u64) -> eyre::Result<U256> {
            let bid: BlockId = BlockNumber::Number(b.into()).into();
            Ok(p.get_balance(a, Some(bid)).await?)
        }
        let mut acc: BTreeMap<usize, Fr> = BTreeMap::new();
        for a in changed {
            let i = indexer.index_for(a);
            let ou = bal_at(&provider, a, prev_block).await?;
            let nu = bal_at(&provider, a, new_block).await?;
            if ou != nu {
                *acc.entry(i).or_insert_with(|| Fr::from(0u64)) += fr_from_u256(nu) - fr_from_u256(ou);
            }
        }
        indexer.save(&index_db)?;

        let beta: Vec<usize> = acc.keys().copied().collect();
        let delta_fr: Vec<Fr> = acc.values().copied().collect();

        // Update C
        let mut gc_new = gc_prev;
        for (&i, &d) in beta.iter().zip(delta_fr.iter()) {
            if d != Fr::from(0u64) {
                gc_new = ctx.update_commitment(gc_new, i, d);
            }
        }
        let gc_hex = g1_to_hex(&gc_new);

        // Append journal
        let delta_hex: Vec<String> = delta_fr.iter().map(|f| fr_to_hex(f)).collect();
        let lines = iter_lines_filtered(&journal_path, &srs_id, n, logn)?;
        if !already_pinned_block(&lines, new_block, &gc_hex)? {
            let j = JournalLine {
                block_number: new_block,
                n,
                logn,
                srs_id: srs_id.clone(),
                changed_indices: beta.clone(),
                delta_hex,
                gc_hex: gc_hex.clone(),
            };
            append_line(&journal_path, &j)?;
        }

        // Optional witness maintenance for α
        let (single_proofs, aggregated_proof_hex, verify_multi_ok) = if update_proofs {
            // Rehydrate previous α witnesses from snapshot
            let mut prev_gq: HashMap<usize, G1> = HashMap::new();
            for sp in &prev.single_proofs {
                let i = sp.index;
                let gq = g1_from_hex(&sp.gq_hex)?;
                prev_gq.insert(i, gq);
            }
            if alpha_indices.iter().any(|i| !prev_gq.contains_key(i)) {
                bail!("--update-proofs: previous snapshot must include per-index α proofs");
            }
            let old_gq_alpha: Vec<G1> = alpha_indices.iter().map(|i| *prev_gq.get(i).unwrap()).collect();
            let gq_alpha_new = ctx.update_witnesses_batch(&alpha_indices, &old_gq_alpha, &beta, &delta_fr);

            let alpha_vals_new: Vec<Fr> = new_bal_alpha.iter().map(|u| fr_from_u256(*u)).collect();
            let gq_agg = ctx.aggregate_proof(&alpha_indices, &gq_alpha_new);
            let ok = ctx.verify_multi(&vp, gc_new, &alpha_indices, &alpha_vals_new, gq_agg);

            let proofs = alpha_indices.iter().enumerate().map(|(k, &i)| SingleProof {
                index: i,
                address: prev.addresses[k].clone(),
                balance_wei: new_bal_alpha[k].to_string(),
                value_hex: fr_to_hex(&alpha_vals_new[k]),
                gq_hex: g1_to_hex(&gq_alpha_new[k]),
            }).collect::<Vec<_>>();

            (proofs, Some(g1_to_hex(&gq_agg)), Some(ok))
        } else {
            (Vec::<SingleProof>::new(), None, None)
        };

        let out_json = SnapshotOut {
            block_number: new_block,
            n,
            logn,
            srs_id,
            gc_hex,
            indices: prev.indices,
            addresses: prev.addresses,
            balances_wei: new_bal_alpha.iter().map(|u| u.to_string()).collect(),
            single_proofs,
            aggregated_proof_hex,
            verify_multi_ok,
            universe_mode: prev.universe_mode,
        };
        fs::write(out, serde_json::to_vec_pretty(&out_json)?)?;
        eprintln!("advance → journal+snapshot ok");
        Ok(())
    })
}

fn cmd_query_at(
    logn: usize,
    srs: PathBuf,
    index_db: PathBuf,
    ipc: String,
    from_snapshot: PathBuf,
    journal: PathBuf,
    target_block: u64,
    out: PathBuf,
) -> Result<()> {
    tokio::runtime::Runtime::new()?.block_on(async move {
        let n = 1usize << logn;
        let (vp, srs_id) = load_or_create_srs(&srs, logn)?;
        let ctx = make_ctx(&vp, logn);

        let Some(indexer) = Indexer::load(&index_db)? else { bail!("index DB missing"); };
        if indexer.n != n || indexer.srs_id != srs_id { bail!("index DB != SRS"); }

        let snap: SnapshotOut = serde_json::from_slice(&fs::read(&from_snapshot)?)?;
        if snap.logn != logn || snap.n != n || snap.srs_id != srs_id { bail!("snapshot invariants mismatch"); }

        let s_block = snap.block_number;
        if target_block > s_block { bail!("target block {} > snapshot {}", target_block, s_block); }
        if snap.single_proofs.is_empty() { bail!("snapshot has no per-index proofs; rerun snapshot/advance with --prove/--update-proofs"); }

        let alpha_indices = snap.indices.clone();
        let alpha_addrs: Vec<Address> = snap.addresses.iter().map(|s| Address::from_str(s)).collect::<Result<_, _>>()?;
        let gc_S = g1_from_hex(&snap.gc_hex)?;

        // read journal lines and accumulate negated deltas over (B, S]
        let lines = iter_lines_filtered(&journal, &srs_id, n, logn)?;
        let mut acc: BTreeMap<usize, Fr> = BTreeMap::new();
        for j in lines.iter() {
            if j.block_number > s_block || j.block_number <= target_block { continue; }
            for (i, dh) in j.changed_indices.iter().zip(j.delta_hex.iter()) {
                *acc.entry(*i).or_insert_with(|| Fr::from(0u64)) -= fr_from_hex(dh)?;
            }
        }

        // rewind commitment to B
        let mut gc_B = gc_S;
        for (&i, &dneg) in acc.iter() {
            if dneg != Fr::from(0u64) {
                gc_B = ctx.update_commitment(gc_B, i, dneg);
            }
        }
        if let Some(pinned) = pinned_gc_at(&lines, target_block) {
            if pinned != g1_to_hex(&gc_B) {
                bail!("gc_B mismatch vs pinned journal C_B");
            }
        }

        // rewind witnesses (α at S -> α at B)
        let mut prev_gq = HashMap::<usize, G1>::new();
        for sp in &snap.single_proofs {
            prev_gq.insert(sp.index, g1_from_hex(&sp.gq_hex)?);
        }
        let old_gq_alpha: Vec<G1> = alpha_indices.iter().map(|i| *prev_gq.get(i).expect("missing α witness")).collect();
        let (beta_rewind, val_rewind): (Vec<_>, Vec<_>) = acc.into_iter().unzip();
        let gq_alpha_B = if beta_rewind.is_empty() {
            old_gq_alpha
        } else {
            ctx.update_witnesses_batch(&alpha_indices, &old_gq_alpha, &beta_rewind, &val_rewind)
        };

        // authoritative α values at B
        let provider = provider_via_ipc(&ipc).await?;
        let vals_u = fetch_balances_ipc(&provider, &alpha_addrs, target_block).await?;
        let vals_fr: Vec<Fr> = vals_u.iter().map(|u| fr_from_u256(*u)).collect();

        // verify multi
        let gq_agg = ctx.aggregate_proof(&alpha_indices, &gq_alpha_B);
        let ok = ctx.verify_multi(&vp, gc_B, &alpha_indices, &vals_fr, gq_agg);

        // emit
        let proofs_B: Vec<SingleProof> = alpha_indices.iter().enumerate().map(|(k, &i)| SingleProof {
            index: i,
            address: snap.addresses[k].clone(),
            balance_wei: vals_u[k].to_string(),
            value_hex: fr_to_hex(&vals_fr[k]),
            gq_hex: g1_to_hex(&gq_alpha_B[k]),
        }).collect();

        let out_json = QueryAtOut {
            query_block: target_block,
            n,
            logn,
            srs_id,
            gc_hex: g1_to_hex(&gc_B),
            indices: snap.indices,
            addresses: snap.addresses,
            single_proofs: proofs_B,
            aggregated_proof_hex: g1_to_hex(&gq_agg),
            verify_multi_ok: ok,
            history_engine: "batched-rewind-baseline".into(),
        };
        fs::write(out, serde_json::to_vec_pretty(&out_json)?)?;
        eprintln!("query-at {}", target_block);
        Ok(())
    })
}
