
// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

/**
 * EmotionLog — Blockchain Integrated Emotion Detection System
 * ===========================================================
 * Stores tamper-proof emotion detection records on Ethereum.
 * Deploy on Ganache (local testnet) using deploy_contract.py.
 */
contract EmotionLog {

    // ── Data structure ────────────────────────────────────────────────────

    struct EmotionRecord {
        address userId;        // wallet address = unique user ID
        string  emotion;       // e.g. "happy", "sad", "angry"
        uint8   imageConf;     // image model confidence 0-100
        uint8   audioConf;     // audio model confidence 0-100
        uint8   fusedConf;     // fused confidence 0-100
        uint256 timestamp;     // Unix timestamp
        string  inputType;     // "image_only" | "audio_only" | "both"
    }

    EmotionRecord[] public records;
    uint256 public recordCount;

    // ── Events ────────────────────────────────────────────────────────────

    event EmotionLogged(
        uint256 indexed recordId,
        address indexed userId,
        string  emotion,
        uint8   fusedConf,
        uint256 timestamp
    );

    // ── Log a new emotion detection result ────────────────────────────────

    function logEmotion(
        address _userId,
        string  memory _emotion,
        uint8   _imageConf,
        uint8   _audioConf,
        uint8   _fusedConf,
        string  memory _inputType
    ) public returns (uint256) {
        EmotionRecord memory rec = EmotionRecord({
            userId:    _userId,
            emotion:   _emotion,
            imageConf: _imageConf,
            audioConf: _audioConf,
            fusedConf: _fusedConf,
            timestamp: block.timestamp,
            inputType: _inputType
        });

        records.push(rec);
        recordCount++;

        uint256 newId = records.length - 1;
        emit EmotionLogged(newId, _userId, _emotion, _fusedConf, block.timestamp);
        return newId;
    }

    // ── Getters ───────────────────────────────────────────────────────────

    function getRecord(uint256 _id) public view returns (
        address userId,
        string memory emotion,
        uint8  imageConf,
        uint8  audioConf,
        uint8  fusedConf,
        uint256 timestamp,
        string memory inputType
    ) {
        require(_id < records.length, "Record does not exist");
        EmotionRecord storage r = records[_id];
        return (r.userId, r.emotion, r.imageConf, r.audioConf,
                r.fusedConf, r.timestamp, r.inputType);
    }

    function getLatestRecords(uint256 count) public view returns (
        uint256[] memory ids,
        string[]  memory emotions,
        uint8[]   memory confs,
        uint256[] memory timestamps
    ) {
        uint256 n = count > records.length ? records.length : count;
        ids        = new uint256[](n);
        emotions   = new string[](n);
        confs      = new uint8[](n);
        timestamps = new uint256[](n);

        for (uint256 i = 0; i < n; i++) {
            uint256 idx = records.length - 1 - i;
            ids[i]        = idx;
            emotions[i]   = records[idx].emotion;
            confs[i]      = records[idx].fusedConf;
            timestamps[i] = records[idx].timestamp;
        }
        return (ids, emotions, confs, timestamps);
    }

    function getTotalRecords() public view returns (uint256) {
        return records.length;
    }
}
