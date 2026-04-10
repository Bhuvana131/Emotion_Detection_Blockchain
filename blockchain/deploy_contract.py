
"""
deploy_contract.py
==================
Compiles EmotionLog.sol and deploys it to local Ganache.
Run ONCE after starting Ganache.

Requirements:
  pip install py-solc-x web3

Usage:
  python blockchain/deploy_contract.py
"""

import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from web3 import Web3
from config import GANACHE_URL, CONTRACT_BUILD_FILE

CONTRACT_SOURCE = os.path.join(os.path.dirname(__file__), "EmotionLog.sol")
DEPLOYED_ADDRESS_FILE = os.path.join(os.path.dirname(__file__), "deployed_address.txt")


def compile_contract():
    """Compile EmotionLog.sol using py-solc-x."""
    try:
        from solcx import compile_source, install_solc
        install_solc("0.8.0")
        print("[BLOCKCHAIN] Compiling EmotionLog.sol ...")
        with open(CONTRACT_SOURCE) as f:
            source = f.read()
        compiled = compile_source(source, output_values=["abi", "bin"],
                                  solc_version="0.8.0")
        contract_id = "<stdin>:EmotionLog"
        return compiled[contract_id]["abi"], compiled[contract_id]["bin"]
    except ImportError:
        print("[ERROR] py-solcx not installed. Run:  pip install py-solc-x")
        sys.exit(1)


def deploy(abi, bytecode):
    """Deploy contract to Ganache and save ABI + address."""
    w3 = Web3(Web3.HTTPProvider(GANACHE_URL))
    if not w3.is_connected():
        print(f"[ERROR] Cannot connect to Ganache at {GANACHE_URL}")
        print("        Make sure Ganache is running (see README step 3).")
        sys.exit(1)

    deployer = w3.eth.accounts[0]
    print(f"[BLOCKCHAIN] Deploying from account: {deployer}")

    Contract = w3.eth.contract(abi=abi, bytecode=bytecode)
    tx_hash  = Contract.constructor().transact({"from": deployer, "gas": 3_000_000})
    receipt  = w3.eth.wait_for_transaction_receipt(tx_hash)
    address  = receipt["contractAddress"]

    print(f"[BLOCKCHAIN] Contract deployed at: {address}")
    print(f"[BLOCKCHAIN] Tx hash:              {tx_hash.hex()}")

    # Save ABI + address for runtime use
    os.makedirs(os.path.dirname(CONTRACT_BUILD_FILE), exist_ok=True)
    with open(CONTRACT_BUILD_FILE, "w") as f:
        json.dump({"abi": abi, "address": address}, f, indent=2)
    with open(DEPLOYED_ADDRESS_FILE, "w") as f:
        f.write(address)

    print(f"[BLOCKCHAIN] Build file saved → {CONTRACT_BUILD_FILE}")
    return address


if __name__ == "__main__":
    abi, bytecode = compile_contract()
    deploy(abi, bytecode)