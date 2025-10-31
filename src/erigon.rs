use ethers_core::types::{Address, BlockId, BlockNumber, U256};
use ethers_providers::{Ipc, Provider};
use ethers_providers::Middleware;   

use eyre::{Result, eyre};
use serde::Deserialize;
use serde_json::json;
use std::collections::HashSet;

pub async fn provider_via_ipc(ipc_path: &str) -> Result<Provider<Ipc>> {
    let ipc_client = Ipc::connect(ipc_path.to_string()).await?;
    Ok(Provider::new(ipc_client))
}

pub async fn fetch_balances_ipc(
    provider: &Provider<Ipc>,
    addrs: &[Address],
    block_num: u64,
) -> Result<Vec<U256>> {
    let bid: BlockId = BlockNumber::Number(block_num.into()).into();
    let mut v = Vec::with_capacity(addrs.len());
    for a in addrs {
        v.push(provider.get_balance(*a, Some(bid)).await?);
    }
    Ok(v)
}

pub async fn collect_touched_accounts(
    provider: &Provider<Ipc>,
    block_num: u64,
) -> eyre::Result<HashSet<Address>> {
    let mut out = HashSet::new();

    // --- Try debug tracer first ---------------------------------------------
    #[derive(Deserialize)]
    struct CallNode {
        #[serde(default)]
        from: Option<Address>,
        #[serde(default)]
        to: Option<Address>,
        #[serde(default)]
        calls: Option<Vec<CallNode>>,
    }

    let params = json!([format!("0x{:x}", block_num), { "tracer": "callTracer" }]);

    // ethers v2: request<T=params, R=response>
    let try_trace = provider
        .request::<serde_json::Value, serde_json::Value>(
            "debug_traceBlockByNumber",
            params,
        )
        .await;

    if let Ok(val) = try_trace {
        if let Some(arr) = val.as_array() {
            for tx_entry in arr {
                if let Some(result) = tx_entry.get("result") {
                    if let Ok(node) = serde_json::from_value::<CallNode>(result.clone()) {
                        fn walk(node: &CallNode, acc: &mut HashSet<Address>) {
                            if let Some(f) = node.from {
                                acc.insert(f);
                            }
                            if let Some(t) = node.to {
                                acc.insert(t);
                            }
                            if let Some(cs) = &node.calls {
                                for c in cs {
                                    walk(c, acc);
                                }
                            }
                        }
                        walk(&node, &mut out);
                    }
                }
            }
        }
    }

    // --- Fallback: scan tx from/to + receipts/logs ---------------------------
    let bid: BlockId = BlockNumber::Number(block_num.into()).into();
    if let Some(block) = provider.get_block_with_txs(bid).await? {
        // Pass 1: from/to
        for tx in &block.transactions {
            // 'from' is non-Option in ethers v2
            out.insert(tx.from);
            if let Some(to) = tx.to {
                out.insert(to);
            }
        }

        // Pass 2: receipts (contracts + log addresses)
        for tx in &block.transactions {
            let hash = tx.hash;
            if let Ok(Some(r)) = provider.get_transaction_receipt(hash).await {
                if let Some(la) = r.contract_address {
                    out.insert(la);
                }
                for lg in r.logs {
                    out.insert(lg.address);
                }
            }
        }
    }

    Ok(out)
}
