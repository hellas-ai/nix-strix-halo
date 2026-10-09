#!/usr/bin/env python3
"""Offline per-rank checkpoint geometry audit and source-whitelisted journal filter."""
import argparse
import collections
import copy
import hashlib
import json
import re
import subprocess
from pathlib import Path

RANKS = {"strix-3":0, "strix-4":1, "strix-2":2, "strix-1":3}
FIELDS = {"rid_sha256", "host_monotonic_ns", "stage", "finished", "prefix_tokens",
          "extend_start", "extend_end", "branching_depth", "raw_tracked_depth",
          "effective_cache_depth", "available_raw_token_count_at_stage",
          "raw_key_token_count", "key_floor", "key_floor_basis", "page_size", "is_bigram"}
OPTIONAL_INTS = {"branching_depth", "raw_tracked_depth"}
INTS = {"host_monotonic_ns", "prefix_tokens", "extend_start", "extend_end",
        "effective_cache_depth", "available_raw_token_count_at_stage", "raw_key_token_count", "key_floor", "page_size"}


def validate(row):
    if not isinstance(row,dict) or set(row)!=FIELDS:raise ValueError("Depth schema mismatch")
    if not isinstance(row["rid_sha256"],str) or not re.fullmatch("[0-9a-f]{64}",row["rid_sha256"]):
        raise ValueError("Missing hashed request identity")
    if any(type(row[k]) is not int or row[k]<0 for k in INTS):raise ValueError("Invalid numeric depth field")
    if any(row[k] is not None and (type(row[k]) is not int or row[k]<0) for k in OPTIONAL_INTS):
        raise ValueError("Invalid optional depth")
    if type(row["finished"]) is not bool or type(row["is_bigram"]) is not bool:raise ValueError("Invalid boolean field")
    if row["stage"] not in ("before_mamba_prepare","before_insert","skip_insert"):raise ValueError("Unknown depth stage")
    if row["key_floor_basis"] not in ("mamba_effective_bound","actual_aligned_key"):raise ValueError("Unknown key basis")
    if row["extend_end"]<row["extend_start"]:raise ValueError("Reversed extension range")
    return row


def journal_record(line):
    """Only numeric/hashed depth and prefill data survives source capture."""
    if "GLM53_CACHE_DEPTH " in line:
        try:
            prefix,body=line.split("GLM53_CACHE_DEPTH ",1)
            rank=re.search(r"\bTP(\d+)\b",prefix)
            if rank is None:raise ValueError("Missing TP rank")
            return {"kind":"depth","tp_rank":int(rank[1]),"row":validate(json.loads(body))}
        except (ValueError,TypeError,KeyError):
            return {"kind":"invalid_depth","line_sha256":hashlib.sha256(line.encode()).hexdigest()}
    match=re.search(r"Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)",line)
    if match:
        return {"kind":"prefill","new_sequences":int(match[1]),"new_tokens":int(match[2]),"cached_tokens":int(match[3])}
    return None


def filter_stream(lines,output):
    for line in lines:
        record=journal_record(line)
        if record is not None:output.write(json.dumps(record,sort_keys=True)+"\n");output.flush()


def static_plan(plan):
    """Copy the exact request plan, distinguishing a new state from retained depth."""
    result=copy.deepcopy(plan)
    result['configuration'].update(SGLANG_GLM53_ADAPTIVE_PREFILL='0',cold_budget=1024,peer_budget=1024)
    seed=next(r for r in result['requests'] if r['label']=='long-seed')
    if seed['prompt_len']!=len(seed['payload']['input_ids']):raise ValueError('Invalid long seed length')
    geometry=[]
    for prefix in range(0,seed['prompt_len'],1024):
        end=min(prefix+1024,seed['prompt_len'])
        depth=end//1024*1024 if end//1024>prefix//1024 else None
        case={'prefix':prefix,'extend':end-prefix,'tracked_depth':depth}
        if depth is None and prefix>=1024:case['previously_donated_depth']=prefix//1024*1024
        geometry.append(case)
    result['expected_seed_geometry']['long-seed']=geometry
    return result


def analyze(plan,journals):
    labels={hashlib.sha256(r["payload"]["rid"].encode()).hexdigest():r["label"] for r in plan["requests"]}
    if len(labels)!=11 or set(journals)!=set(RANKS):raise ValueError("Require exact11 identities and four rank journals")
    failures=[];observations={};rank_signatures={};unknown={}
    def signature(row):return tuple((k,row[k]) for k in sorted(FIELDS-{"host_monotonic_ns"}))
    for host,path in journals.items():
        rows=[];unknown[host]=0
        for number,line in enumerate(path.read_text().splitlines(),1):
            try:record=json.loads(line)
            except (ValueError,TypeError):
                failures.append(f"{host}:{number}: invalid filtered record");continue
            if not isinstance(record,dict):failures.append(f"{host}:{number}: invalid filtered record");continue
            if record.get("kind")=="invalid_depth":failures.append(f"{host}:{number}: invalid depth schema");continue
            if record.get("kind")!="depth":continue
            try:row=validate(record["row"])
            except (ValueError,KeyError):failures.append(f"{host}:{number}: invalid depth schema");continue
            if type(record.get("tp_rank")) is not int or record["tp_rank"]!=RANKS[host]:failures.append(f"{host}:{number}: rank mismatch")
            if row["rid_sha256"] not in labels:unknown[host]+=1;continue
            label=labels[row["rid_sha256"]];rows.append(dict(label=label,**row))
            if row["page_size"]!=1024 or row["is_bigram"]:failures.append(f"{host}:{label}: unsupported key mapping")
            if row["stage"] in ("before_insert","skip_insert"):
                prior=[p for p in rows[:-1] if p["rid_sha256"]==row["rid_sha256"] and p["stage"]=="before_mamba_prepare"
                       and all(p[k]==row[k] for k in ("finished","extend_start","extend_end","raw_tracked_depth","effective_cache_depth"))]
                if not prior:failures.append(f"{host}:{label}: missing matching before-prepare provenance")
            if row["stage"]=="before_insert":
                if row["key_floor_basis"]!="actual_aligned_key":failures.append(f"{host}:{label}: not actual aligned key")
                depth=row["effective_cache_depth"]
                if depth>0 and not (row["raw_tracked_depth"]==depth==row["key_floor"] and depth%1024==0):
                    failures.append(f"{host}:{label}: tracked/effective/key mismatch")
                if row["key_floor"]>0 and depth<=0:failures.append(f"{host}:{label}: key without checkpoint")
                if row["raw_key_token_count"]//1024*1024!=row["key_floor"]:failures.append(f"{host}:{label}: raw key floor differs")
            if row["stage"]=="skip_insert" and (row["effective_cache_depth"]!=0 or row["key_floor"]!=0):
                failures.append(f"{host}:{label}: skipped nonzero cache depth")
        seen={r["label"] for r in rows}
        terminal={r["label"] for r in rows if r["stage"] in ("before_insert","skip_insert")}
        for label in set(labels.values())-terminal:failures.append(f"{host}:{label}: no insert/skip observation")
        for label in set(labels.values())-seen:failures.append(f"{host}:{label}: no diagnostic observation")
        for label,expected in plan["expected_seed_geometry"].items():
            for checkpoint in expected:
                end=checkpoint["prefix"]+checkpoint["extend"]
                matching=[(index,r) for index,r in enumerate(rows) if r["label"]==label
                          and r["stage"] in ("before_insert","skip_insert")
                          and r["extend_start"]==checkpoint["prefix"] and r["extend_end"]==end]
                if len(matching)!=1:
                    failures.append(f"{host}:{label}: required unique source geometry not observed at{end}");continue
                index,row=matching[0];depth=checkpoint['tracked_depth']
                if depth is None:
                    if row['raw_tracked_depth'] is not None or row['effective_cache_depth']!=0 or row['key_floor']!=0:
                        failures.append(f"{host}:{label}: unexpected donation in null tail at{end}")
                elif not (row['stage']=='before_insert' and row['raw_tracked_depth']==depth
                          and row['effective_cache_depth']==depth and row['key_floor']==depth):
                    failures.append(f"{host}:{label}: required source geometry not observed at{end}")
                retained=checkpoint.get('previously_donated_depth')
                if retained is not None:
                    if type(retained) is not int or retained<=0 or retained%1024 or retained!=checkpoint['prefix']:
                        raise ValueError('Invalid previously donated static depth')
                    prior=any(p['label']==label and p['stage']=='before_insert' and p['extend_end']==retained
                              and p['raw_tracked_depth']==retained==p['effective_cache_depth']==p['key_floor']
                              for p in rows[:index])
                    if not prior:failures.append(f"{host}:{label}: missing preceding aligned donation at{retained}")
        observations[host]=rows
        rank_signatures[host]=collections.Counter(signature({k:r[k] for k in FIELDS}) for r in rows)
    first=rank_signatures["strix-3"]
    for host,signature_counts in rank_signatures.items():
        if signature_counts!=first:failures.append(host+": per-request metadata differs across ranks")
    return {"status":"PASS" if not failures else "FAIL","failures":failures,"rid_sha256_to_label":labels,
            "observed":observations,"unmapped_startup_or_other_request_events":unknown,
            "scope":"Actual logged host donation/key metadata, no GPU tensor reads. Direct state numerics have separate proof.",
            "numerical_equivalence":"UNASSESSED","performance_claim":False}


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="action",required=True)
    f=sub.add_parser("filter");f.add_argument("--since",type=int,required=True)
    a=sub.add_parser("analyze");a.add_argument("--plan",type=Path,required=True);a.add_argument("--journals",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    p=sub.add_parser("plan-static");p.add_argument("--plan",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.action=="filter":
        import sys
        child=subprocess.Popen(["journalctl","-u","glm53-serve","--no-pager","-o","cat","--since","@"+str(args.since)],
                               stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
        filter_stream(child.stdout,sys.stdout)
        raise SystemExit(child.wait())
    if args.action=='plan-static':
        args.out.write_text(json.dumps(static_plan(json.loads(args.plan.read_text())),indent=2)+'\n')
        print(json.dumps({'plan':str(args.out),'scope':'Prospective static source geometry; requests preserved'}));return
    report=analyze(json.loads(args.plan.read_text()),{host:args.journals/(host+"-journal.jsonl") for host in RANKS})
    args.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"status":report["status"],"failures":report["failures"]}))
    raise SystemExit(0 if report["status"]=="PASS" else 1)


if __name__=="__main__":main()
