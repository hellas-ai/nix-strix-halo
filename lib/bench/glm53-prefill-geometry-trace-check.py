#!/usr/bin/env python3
"""Check local filtered geometry JSONL, including missing/dropped-record refusal."""
import argparse
import hashlib
import json
from pathlib import Path
import re

RID = re.compile(r"glm53-serial-prefix-control-v1-(scores|full)-(NORMAL|A|B)-(warm-[0-3]|measure-[1-3])\Z")
SHA = re.compile(r"[0-9a-f]{64}\Z")
COMMON = {"version", "kind", "serial", "epoch", "rank", "previous_sha256"}
FIELDS = {
    "submitted": {"event_id", "mode", "peers", "live_M"},
    "completed": {"event_id", "mode", "live_M", "executed_M", "executed_bs", "dispatch", "deferred_ops", "peers"},
    "donation": {"lifecycle_id", "request_sha256", "prefix_sha256", "depth", "keep_index", "inserted", "finished", "source_event", "slot_logical", "slot_physical"},
    "match": {"lifecycle_id", "request_sha256", "prefix_sha256", "depth", "cow", "donation_id"},
    "request_finished": {"request_sha256"},
    "reset_completed": {"submitted_total", "completed_total", "requests", "finished", "pending"},
}
PEER = {"request_sha256", "marked", "origin_sha256", "origin_len", "chunk_sha256", "seq_len", "prefix_len", "extend_len", "req_slot", "checkpoint_depth", "keep_index", "track_depth_encoded", "track_mask", "needs_clear", "slots_logical", "slots_physical", "cow_match_event"}


def integer(value, minimum=0):
    assert type(value) is int and value >= minimum
    return value


def digest(value):
    assert type(value) is str and SHA.fullmatch(value)
    return value


def validate(records, expected_rids, rank):
    assert records and expected_rids and len(set(expected_rids)) == len(expected_rids)
    assert all(RID.fullmatch(rid) for rid in expected_rids)
    expected = {hashlib.sha256(rid.encode()).hexdigest() for rid in expected_rids}
    integer(rank); assert rank < 4
    previous = "0" * 64
    epoch = 0
    submitted, completed, finished, observed = {}, {}, set(), set()
    epoch_requests, epoch_finished = set(), set()
    lifecycles, donations, matches = set(), {}, {}
    cache = {}
    for serial, record in enumerate(records):
        kind = record["kind"]
        extra = {"source_event", "slot_logical", "slot_physical"} if kind == "match" and record.get("depth", 0) else set()
        assert kind in FIELDS and set(record) == COMMON | FIELDS[kind] | extra
        assert record["version"] == 1 and integer(record["serial"]) == serial
        assert record["rank"] == rank and integer(record["epoch"]) == epoch
        assert digest(record["previous_sha256"]) == previous
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        previous = hashlib.sha256(encoded.encode()).hexdigest()
        if kind == "submitted":
            event = integer(record["event_id"])
            assert event == len(submitted) and record["mode"] in ("EXTEND", "DECODE")
            assert 1 <= integer(record["peers"]) <= 4 and integer(record["live_M"], 1)
            submitted[event] = record
        elif kind == "completed":
            event = integer(record["event_id"])
            assert event in submitted and event not in completed
            start = submitted[event]
            assert start["epoch"] == epoch and record["mode"] == start["mode"]
            assert record["live_M"] == start["live_M"] and len(record["peers"]) == start["peers"]
            assert record["dispatch"] in ("eager", "prefill_graph", "decode_graph")
            if record["mode"] == "EXTEND":
                assert integer(record["executed_M"], 1) >= record["live_M"]
                assert integer(record["executed_bs"], 1) >= len(record["peers"])
            else:
                assert record["executed_M"] is None and record["executed_bs"] is None
            assert set(record["deferred_ops"]) <= {"mamba_cow_src_indices", "mamba_cow_dst_indices", "mamba_clear_indices"}
            for values in record["deferred_ops"].values():
                assert len(values) <= 4
                for value in values: integer(value, 1)
            for peer in record["peers"]:
                assert set(peer) == PEER
                rid = digest(peer["request_sha256"]); digest(peer["origin_sha256"])
                assert type(peer["marked"]) is bool and type(peer["needs_clear"]) is bool
                integer(peer["origin_len"], 1); integer(peer["seq_len"], 1); integer(peer["req_slot"], 1)
                integer(peer["keep_index"]); assert peer["keep_index"] in (0, 1)
                assert type(peer["track_mask"]) is bool
                if peer["checkpoint_depth"] is not None: integer(peer["checkpoint_depth"], 1)
                for key in ("slots_logical", "slots_physical"):
                    slots = peer[key]; assert len(slots) == 6 and len(set(slots[:3])) == 3
                    for value in slots[:3] + slots[4:]: integer(value, 1)
                    integer(slots[3], -1)
                    assert slots[5] == slots[0], "Request-to-active mapping differs"
                assert peer["slots_logical"] == peer["slots_physical"]
                if record["mode"] == "EXTEND":
                    digest(peer["chunk_sha256"])
                    assert integer(peer["seq_len"]) - integer(peer["prefix_len"]) == integer(peer["extend_len"], 1)
                else:
                    assert all(peer[key] is None for key in ("chunk_sha256", "prefix_len", "extend_len"))
                if peer["marked"]:
                    assert rid in expected, "Unexpected marked request"
                    epoch_requests.add(rid); observed.add(rid)
                if peer["cow_match_event"] is not None:
                    match = matches[integer(peer["cow_match_event"])]
                    assert match["request_sha256"] == rid and match["depth"] == peer["prefix_len"]
                    assert peer["slots_logical"][3] == match["slot_logical"]
            completed[event] = record
        elif kind in ("match", "donation"):
            life = integer(record["lifecycle_id"])
            assert life not in lifecycles
            lifecycles.add(life)
            rid = digest(record["request_sha256"]); digest(record["prefix_sha256"])
            assert rid in expected
            integer(record["depth"])
            if record["depth"]:
                source = integer(record["source_event"]); assert source in completed
                assert completed[source]["epoch"] == epoch
                logical = integer(record["slot_logical"], 1); assert integer(record["slot_physical"], 1) == logical
            if kind == "donation":
                assert record["depth"] > 0 and record["keep_index"] in (0, 1)
                assert type(record["inserted"]) is bool and type(record["finished"]) is bool
                row = next(p for p in completed[source]["peers"] if p["request_sha256"] == rid)
                assert row["track_mask"] and row["slots_logical"][record["keep_index"] + 1] == logical
                assert row["slots_logical"][4] == logical, "Donation does not select the recorded checkpoint write slot"
                assert (row["checkpoint_depth"] if completed[source]["mode"] == "EXTEND" else row["seq_len"]) == record["depth"]
                if record["inserted"]: cache[record["prefix_sha256"]] = life
                else: assert record["prefix_sha256"] in cache
                donations[life] = record
            else:
                assert type(record["cow"]) is bool
                if record["depth"]:
                    donation = donations[integer(record["donation_id"])]
                    assert record["donation_id"] == cache[record["prefix_sha256"]]
                    assert donation["prefix_sha256"] == record["prefix_sha256"]
                    assert donation["depth"] == record["depth"] and donation["slot_logical"] == logical
                else: assert record["donation_id"] is None
                matches[life] = record
        elif kind == "request_finished":
            rid = digest(record["request_sha256"])
            assert rid in expected and rid not in finished
            finished.add(rid); epoch_finished.add(rid)
        else:
            assert integer(record["submitted_total"]) == len(submitted) == len(completed) == integer(record["completed_total"])
            assert integer(record["pending"]) == 0
            assert integer(record["requests"]) == len(epoch_requests) == integer(record["finished"]) == len(epoch_finished)
            assert epoch_requests == epoch_finished
            epoch += 1; epoch_requests.clear(); epoch_finished.clear(); cache.clear()
    assert records[-1]["kind"] == "reset_completed", "Missing closing reset summary"
    assert observed == expected == finished and submitted.keys() == completed.keys()
    assert any(r["mode"] == "EXTEND" for r in completed.values()), "No prefill coverage"
    return {"status": "PASS_COMPLETE_GEOMETRY_INVENTORY", "rank": rank, "records": len(records),
        "requests": len(expected), "forwards": len(completed), "epochs": epoch,
        "final_chain_sha256": previous, "state_contents_attested": False,
        "per_layer_dispatch_attested": False, "sampling_law_pass": False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jsonl", type=Path, required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--expected-rid", action="append", required=True)
    args=p.parse_args()
    records=[json.loads(line) for line in args.jsonl.read_text().splitlines()]
    receipt=validate(records, args.expected_rid, args.rank)
    receipt["input_sha256"]=hashlib.sha256(args.jsonl.read_bytes()).hexdigest()
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__": main()
