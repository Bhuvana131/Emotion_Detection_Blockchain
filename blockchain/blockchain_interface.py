

"""
blockchain_interface.py
=======================
Handles all interactions with the deployed EmotionLog smart contract.
"""

import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from web3 import Web3
from config import GANACHE_URL, CONTRACT_BUILD_FILE

_w3       = None
_contract = None


def _connect():
    global _w3, _contract
    if _w3 and _w3.is_connected() and _contract:
        return True

    _w3 = Web3(Web3.HTTPProvider(GANACHE_URL))
    if not _w3.is_connected():
        print(f"[WARN] Blockchain not available at {GANACHE_URL}. "
              "Logging will be skipped.")
        return False

    if not os.path.exists(CONTRACT_BUILD_FILE):
        print("[WARN] Contract build file not found. "
              "Run  python blockchain/deploy_contract.py  first.")
        return False

    with open(CONTRACT_BUILD_FILE) as f:
        build = json.load(f)

    _contract = _w3.eth.contract(
        address=build["address"],
        abi=build["abi"],
    )
    print(f"[BLOCKCHAIN] Connected  |  contract @ {build['address']}")
    return True


def log_emotion(emotion: str,
                image_conf: float = 0.0,
                audio_conf: float = 0.0,
                fused_conf: float = 0.0,
                input_type: str = "both") -> dict:
    """
    Write one emotion detection event to the blockchain.

    Returns dict with tx_hash and record_id, or error info.
    """
    if not _connect():
        return {"success": False, "error": "Blockchain not connected"}

    try:
        sender = _w3.eth.accounts[0]
        tx_hash = _contract.functions.logEmotion(
            sender,
            emotion,
            int(image_conf),
            int(audio_conf),
            int(fused_conf),
            input_type,
        ).transact({"from": sender, "gas": 500_000})

        receipt = _w3.eth.wait_for_transaction_receipt(tx_hash)
        record_id = _contract.functions.getTotalRecords().call() - 1

        result = {
            "success":   True,
            "tx_hash":   tx_hash.hex(),
            "record_id": record_id,
            "block":     receipt["blockNumber"],
            "gas_used":  receipt["gasUsed"],
        }
        print(f"[BLOCKCHAIN] Logged  emotion={emotion}  "
              f"conf={fused_conf}%  tx={tx_hash.hex()[:16]}...")
        return result

    except Exception as e:
        print(f"[BLOCKCHAIN ERROR] {e}")
        return {"success": False, "error": str(e)}


def get_record(record_id: int) -> dict:
    """Fetch a single record by ID."""
    if not _connect():
        return {}
    r = _contract.functions.getRecord(record_id).call()
    return {
        "userId":    r[0],
        "emotion":   r[1],
        "imageConf": r[2],
        "audioConf": r[3],
        "fusedConf": r[4],
        "timestamp": r[5],
        "inputType": r[6],
    }


def get_latest_records(count: int = 10) -> list:
    """Fetch the most recent N records."""
    if not _connect():
        return []
    try:
        ids, emotions, confs, timestamps = \
            _contract.functions.getLatestRecords(count).call()
        return [
            {"id": ids[i], "emotion": emotions[i],
             "confidence": confs[i], "timestamp": timestamps[i]}
            for i in range(len(ids))
        ]
    except Exception as e:
        print(f"[BLOCKCHAIN ERROR] {e}")
        return []


def get_total_records() -> int:
    if not _connect():
        return 0
    return _contract.functions.getTotalRecords().call()